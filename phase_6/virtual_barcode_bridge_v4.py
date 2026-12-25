
#!/usr/bin/env python3
"""
TWO-MIRROR BARCODE BRIDGE V4

Independent per-sample processing using V4.1 calibration.

V4 features:
- Multi-variant candidate detection.
- Duplicate suppression.
- M/T reference distance reporting.
- ZXing primary decoding.
- Independent decoding of original crop and 2D decoder strip.
- EAN-13 checksum validation.
- Custom 1D profile decoder retained as secondary diagnostic.
- No fabricated left/right stitching.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

try:
    import zxingcpp
except ImportError:
    zxingcpp = None


LEFT_NAME = "left_mirror_rectified_raw.png"
RIGHT_NAME = "right_mirror_rectified_raw.png"
MIDDLE_NAME = "middle_real_tube_crop.png"


# ============================================================
# DECODER LOADING
# ============================================================

def load_decoder(path: Path):
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Cannot find decoder: {path}")

    spec = importlib.util.spec_from_file_location(
        "existing_auto_decode",
        str(path)
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load decoder: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for name in ("locate", "straighten", "decode_profile"):
        if not hasattr(module, name):
            raise RuntimeError(
                f"Decoder is missing {name}()"
            )

    return module


# ============================================================
# IMAGE AND CALIBRATION INPUT
# ============================================================

def read_gray(path: Path, required=True):
    img = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None and required:
        raise FileNotFoundError(
            f"Cannot read image: {path}"
        )

    return img


def find_record(sample_dir: Path):
    choices = [
        sample_dir / "calibration_record.json",
        sample_dir / f"calibration_record{sample_dir.name}.json",
    ]

    choices += sorted(
        sample_dir.glob("calibration_record*.json")
    )

    for path in choices:
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"No calibration_record*.json in {sample_dir}"
    )


def load_sample(sample_dir: Path):

    lp = sample_dir / LEFT_NAME
    rp = sample_dir / RIGHT_NAME
    mp = sample_dir / MIDDLE_NAME

    record_path = find_record(sample_dir)

    left = read_gray(lp)
    right = read_gray(rp)
    middle = read_gray(mp, required=False)

    with record_path.open("r", encoding="utf-8") as f:
        record = json.load(f)

    if left.shape != right.shape:
        raise ValueError(
            f"Left/right dimensions differ: "
            f"{left.shape} vs {right.shape}"
        )

    return left, right, middle, record, {
        "left": str(lp),
        "right": str(rp),
        "middle": str(mp) if middle is not None else None,
        "calibration_record": str(record_path),
    }


def get_mt(record, side):

    try:
        m = record["mirrors"][side][
            "reference_point"
        ]["rectified_px"]

        t = record["mirrors"][side][
            "barcode_point"
        ]["rectified_px"]

        return (
            [float(m[0]), float(m[1])],
            [float(t[0]), float(t[1])]
        )

    except (KeyError, TypeError, IndexError, ValueError):
        return None, None


# ============================================================
# GEOMETRY
# ============================================================

def candidate_box_in_image(candidate):

    x0, y0, x1, y1 = map(
        int,
        candidate["box"]
    )

    if candidate.get("orient") == "v":
        return [y0, x0, y1, x1]

    return [x0, y0, x1, y1]


def clamp_box(box, width, height):

    x0, y0, x1, y1 = map(int, box)

    x0 = max(0, min(width - 1, x0))
    x1 = max(x0 + 1, min(width, x1))

    y0 = max(0, min(height - 1, y0))
    y1 = max(y0 + 1, min(height, y1))

    return [x0, y0, x1, y1]


def iou(a, b):

    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])

    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])

    inter = (
        max(0, x1 - x0) *
        max(0, y1 - y0)
    )

    aa = (
        max(0, a[2] - a[0]) *
        max(0, a[3] - a[1])
    )

    ab = (
        max(0, b[2] - b[0]) *
        max(0, b[3] - b[1])
    )

    return inter / (aa + ab - inter + 1e-9)


# ============================================================
# PREPROCESSING
# ============================================================

def preprocessing_variants(gray):

    out = [
        ("original", gray)
    ]

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    out.append(("clahe", enhanced))

    blur = cv2.GaussianBlur(
        enhanced,
        (0, 0),
        1.0
    )

    sharp = cv2.addWeighted(
        enhanced,
        1.5,
        blur,
        -0.5,
        0
    )

    out.append(("clahe_sharpen", sharp))

    for gamma, name in (
        (0.80, "gamma_dark"),
        (1.20, "gamma_bright")
    ):

        lut = np.array(
            [
                min(
                    255,
                    round(
                        ((i / 255.0) ** gamma) * 255
                    )
                )
                for i in range(256)
            ],
            dtype=np.uint8
        )

        out.append(
            (name, cv2.LUT(gray, lut))
        )

    return out


# ============================================================
# CANDIDATE DETECTION
# ============================================================

def detect_view(
    gray,
    view,
    decoder,
    top_k,
    min_score,
    record
):

    h, w = gray.shape

    if view in ("left", "right"):
        m, t = get_mt(record, view)
    else:
        m, t = None, None

    proposals = []

    for variant_name, variant in preprocessing_variants(gray):

        try:
            found = decoder.locate(
                variant,
                top_k=max(top_k * 3, 12)
            )

        except Exception as exc:
            print(
                f"  {view}: {variant_name} "
                f"detector warning: {exc}"
            )
            continue

        for item in found:

            score = float(
                item.get("score", 0.0)
            )

            if score < min_score:
                continue

            box = clamp_box(
                candidate_box_in_image(item),
                w,
                h
            )

            x0, y0, x1, y1 = box

            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0

            proposals.append({
                "view": view,
                "orient": item.get("orient", "?"),
                "score": score,
                "n_bars": int(
                    item.get("n_bars", 0)
                ),
                "box": box,
                "strip": item["strip"].copy(),

                "image_crop": gray[
                    y0:y1,
                    x0:x1
                ].copy(),

                "center": [cx, cy],

                "M": m,
                "T": t,

                "distance_to_T_px": (
                    float(np.hypot(
                        cx - t[0],
                        cy - t[1]
                    )) if t else None
                ),

                "distance_to_M_px": (
                    float(np.hypot(
                        cx - m[0],
                        cy - m[1]
                    )) if m else None
                ),

                "detection_variant": variant_name,
            })

    proposals.sort(
        key=lambda c: c["score"],
        reverse=True
    )

    kept = []

    for candidate in proposals:

        duplicate = any(
            candidate["orient"] == existing["orient"]
            and iou(
                candidate["box"],
                existing["box"]
            ) >= 0.45
            for existing in kept
        )

        if duplicate:
            continue

        kept.append(candidate)

        if len(kept) >= top_k:
            break

    for idx, candidate in enumerate(kept):
        candidate["candidate"] = idx

    return kept


# ============================================================
# EAN-13 VALIDATION
# ============================================================

def valid_ean13(code):

    if not code or len(code) != 13 or not code.isdigit():
        return False

    total = sum(
        int(code[i]) * (
            1 if i % 2 == 0 else 3
        )
        for i in range(12)
    )

    expected = (
        10 - total % 10
    ) % 10

    return expected == int(code[12])


# ============================================================
# ZXING DECODING
# ============================================================

def zxing_read(image):

    if zxingcpp is None:
        return {
            "text": None,
            "format": None,
            "valid_ean13": False,
            "error": "zxing-cpp unavailable"
        }

    if image is None or image.size == 0:
        return {
            "text": None,
            "format": None,
            "valid_ean13": False,
            "error": "empty image"
        }

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:
        gray = image.copy()

    attempts = [
        ("original", gray),

        (
            "rotate_cw",
            cv2.rotate(
                gray,
                cv2.ROTATE_90_CLOCKWISE
            )
        ),

        (
            "rotate_ccw",
            cv2.rotate(
                gray,
                cv2.ROTATE_90_COUNTERCLOCKWISE
            )
        )
    ]

    fallback = None

    for rotation, base in attempts:

        for scale in (1, 2, 3):

            if scale == 1:
                resized = base

            else:
                resized = cv2.resize(
                    base,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC
                )

            padded = cv2.copyMakeBorder(
                resized,
                40,
                40,
                80,
                80,
                cv2.BORDER_CONSTANT,
                value=255
            )

            try:
                results = zxingcpp.read_barcodes(
                    padded
                )

            except Exception:
                continue

            for result in results:

                code = str(
                    result.text or ""
                )

                if not code:
                    continue

                item = {
                    "text": code,
                    "format": str(result.format),
                    "valid_ean13": valid_ean13(code),
                    "rotation": rotation,
                    "scale": scale
                }

                if item["valid_ean13"]:
                    return item

                if fallback is None:
                    fallback = item

    return fallback or {
        "text": None,
        "format": None,
        "valid_ean13": False,
        "error": "ZXing found no barcode"
    }


# ============================================================
# CANDIDATE DECODING
# ============================================================

def decode_candidate(
    image_crop,
    strip,
    decoder
):

    profile = decoder.straighten(strip)

    custom = decoder.decode_profile(
        profile
    )

    crop_result = zxing_read(
        image_crop
    )

    strip_result = zxing_read(
        strip
    )

    crop_code = (
        crop_result["text"]
        if crop_result.get("valid_ean13")
        else None
    )

    strip_code = (
        strip_result["text"]
        if strip_result.get("valid_ean13")
        else None
    )

    if (
        crop_code
        and strip_code
        and crop_code == strip_code
    ):

        primary_code = crop_code
        status = "CONFIRMED_CROP_AND_STRIP"

    elif crop_code and not strip_code:

        primary_code = crop_code
        status = "PROVISIONAL_CROP_ONLY"

    elif strip_code and not crop_code:

        primary_code = strip_code
        status = "PROVISIONAL_STRIP_ONLY"

    elif (
        crop_code
        and strip_code
        and crop_code != strip_code
    ):

        primary_code = None
        status = "CONFLICTING_ZXING_RESULTS"

    else:

        primary_code = None
        status = "NO_ZXING_RESULT"

    result = dict(custom)

    result.update({

        "custom_code": custom.get("code"),
        "custom_corr": custom.get("corr"),
        "custom_stable": custom.get("stable"),
        "custom_pass": custom.get("pass", False),

        "zxing_crop": crop_result,
        "zxing_strip": strip_result,

        "primary_code": primary_code,
        "primary_status": status,

        "primary_accepted": primary_code is not None,

        "primary_confirmed": (
            status == "CONFIRMED_CROP_AND_STRIP"
        )
    })

    if primary_code:

        result["code"] = primary_code
        result["zxing"] = primary_code
        result["verdict"] = status

    elif status == "CONFLICTING_ZXING_RESULTS":

        result["verdict"] = status

    return result


# ============================================================
# VISUALISATION
# ============================================================

def draw_box(img, box, color, label):

    x0, y0, x1, y1 = map(
        int,
        box
    )

    cv2.rectangle(
        img,
        (x0, y0),
        (x1, y1),
        color,
        2
    )

    cv2.putText(
        img,
        label,
        (x0, max(20, y0 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA
    )


def safe_float(value):

    try:
        return float(value)

    except (TypeError, ValueError):
        return None


# ============================================================
# PROCESS ONE SAMPLE
# ============================================================

def process_sample(
    sample_dir,
    out_dir,
    decoder,
    args
):

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    left, right, middle, record, inputs = load_sample(
        sample_dir
    )

    if args.flip_right == "horizontal":
        right = cv2.flip(right, 1)

    elif args.flip_right == "vertical":
        right = cv2.flip(right, 0)

    elif args.flip_right == "both":
        right = cv2.flip(right, -1)

    h, w = left.shape

    px_per_mm = safe_float(
        record.get("px_per_mm")
    )

    mosaic = np.concatenate(
        [left, right],
        axis=1
    )

    cv2.imwrite(
        str(out_dir / "combined_mirror_views.png"),
        mosaic
    )

    view_images = {
        "left": left,
        "right": right
    }

    if middle is not None:
        view_images["middle"] = middle

    all_candidates = []

    for view, image in view_images.items():

        candidates = detect_view(
            image,
            view,
            decoder,
            args.top,
            args.min_score,
            record
        )

        all_candidates.extend(candidates)

        print(
            f"{view.upper()}: "
            f"{len(candidates)} candidate(s) "
            f"after variant merge"
        )

    mirror_vis = cv2.cvtColor(
        mosaic,
        cv2.COLOR_GRAY2BGR
    )

    middle_vis = (
        cv2.cvtColor(
            middle,
            cv2.COLOR_GRAY2BGR
        )
        if middle is not None
        else None
    )

    candidate_rows = []
    individual_results = []

    for candidate in all_candidates:

        view = candidate["view"]
        idx = candidate["candidate"]

        crop_name = (
            f"{view}_candidate_{idx}_crop.png"
        )

        strip_name = (
            f"{view}_candidate_{idx}_decoder_strip.png"
        )

        profile_name = (
            f"{view}_candidate_{idx}_profile.png"
        )

        cv2.imwrite(
            str(out_dir / crop_name),
            candidate["image_crop"]
        )

        cv2.imwrite(
            str(out_dir / strip_name),
            candidate["strip"]
        )

        try:

            profile = np.asarray(
                decoder.straighten(
                    candidate["strip"]
                ),
                dtype=np.float32
            )

            p = (
                (profile - profile.min())
                / (np.ptp(profile) + 1e-9)
                * 255
            ).astype(np.uint8)

            p = cv2.resize(
                p.reshape(1, -1),
                (
                    max(1, len(p)),
                    50
                ),
                interpolation=cv2.INTER_NEAREST
            )

            cv2.imwrite(
                str(out_dir / profile_name),
                p
            )

            decoded = decode_candidate(
                candidate["image_crop"],
                candidate["strip"],
                decoder
            )

            decoded.update({

                "view": view,
                "candidate": idx,

                "detection_variant":
                    candidate["detection_variant"],

                "locator_score":
                    round(candidate["score"], 5),

                "orientation":
                    candidate["orient"],

                "bars":
                    candidate["n_bars"],

                "coordinates_xyxy":
                    candidate["box"],

                "distance_to_T_px":
                    candidate["distance_to_T_px"],

                "distance_to_M_px":
                    candidate["distance_to_M_px"],

                "crop_file": crop_name,
                "decoder_strip_file": strip_name,
                "profile_file": profile_name,
            })

        except Exception as exc:

            decoded = {
                "view": view,
                "candidate": idx,
                "error": str(exc)
            }

        individual_results.append(decoded)

        candidate_rows.append({

            "view": view,
            "candidate": idx,

            "orientation": candidate["orient"],

            "locator_score":
                round(candidate["score"], 5),

            "bars": candidate["n_bars"],

            "coordinates_xyxy":
                candidate["box"],

            "center_xy":
                candidate["center"],

            "distance_to_T_px":
                candidate["distance_to_T_px"],

            "distance_to_M_px":
                candidate["distance_to_M_px"],

            "detection_variant":
                candidate["detection_variant"],

            "crop_file": crop_name,
            "decoder_strip_file": strip_name,
            "profile_file": profile_name,
        })

        if view == "middle":

            draw_box(
                middle_vis,
                candidate["box"],
                (0, 200, 255),
                f"M{idx} {candidate['score']:.2f}"
            )

        else:

            offset = (
                0 if view == "left" else w
            )

            color = (
                (0, 220, 0)
                if view == "left"
                else (255, 160, 0)
            )

            x0, y0, x1, y1 = candidate["box"]

            draw_box(
                mirror_vis,
                [
                    x0 + offset,
                    y0,
                    x1 + offset,
                    y1
                ],
                color,
                f"{view[0].upper()}{idx} "
                f"{candidate['score']:.2f}"
            )

    cv2.imwrite(
        str(out_dir / "detected_mirror_candidates.png"),
        mirror_vis
    )

    if middle_vis is not None:

        cv2.imwrite(
            str(out_dir / "detected_middle_candidates.png"),
            middle_vis
        )

    # Pair hypotheses only.
    # No physical stitching is attempted.

    left_cs = [
        c for c in all_candidates
        if c["view"] == "left"
    ]

    right_cs = [
        c for c in all_candidates
        if c["view"] == "right"
    ]

    pair_hypotheses = []

    for lc in left_cs:

        for rc in right_cs:

            pair_hypotheses.append({

                "left_candidate":
                    lc["candidate"],

                "right_candidate":
                    rc["candidate"],

                "same_detector_orientation":
                    lc["orient"] == rc["orient"],

                "left_center_xy":
                    lc["center"],

                "right_center_xy":
                    rc["center"],

                "left_distance_to_T_px":
                    lc["distance_to_T_px"],

                "right_distance_to_T_px":
                    rc["distance_to_T_px"],

                "left_locator_score":
                    round(lc["score"], 5),

                "right_locator_score":
                    round(rc["score"], 5),

                "status":
                    "unverified_pair_hypothesis_not_stitched"
            })

    # ========================================================
    # BEST INDIVIDUAL RESULT
    # ========================================================

    valid = [
        r for r in individual_results
        if "error" not in r
    ]

    status_priority = {

        "CONFIRMED_CROP_AND_STRIP": 4,

        "PROVISIONAL_CROP_ONLY": 3,

        "PROVISIONAL_STRIP_ONLY": 3,

        "CONFLICTING_ZXING_RESULTS": 1,

        "NO_ZXING_RESULT": 0
    }

    best = max(

        valid,

        key=lambda r: (

            status_priority.get(
                r.get("primary_status"),
                0
            ),

            bool(
                r.get("custom_pass")
            ),

            safe_float(
                r.get("corr")
            ) if safe_float(
                r.get("corr")
            ) is not None else -1,

            safe_float(
                r.get("locator_score")
            ) if safe_float(
                r.get("locator_score")
            ) is not None else -1
        )

    ) if valid else None

    # ========================================================
    # REPORT
    # ========================================================

    report = {

        "sample": sample_dir.name,

        "pipeline_version": "V4",

        "calibration_mode":
            "independent_v4_1_sample_calibration",

        "inputs": inputs,

        "px_per_mm": px_per_mm,

        "zxing_available":
            zxingcpp is not None,

        "geometry_priors": {

            "left_M_T": {
                "M": get_mt(record, "left")[0],
                "T": get_mt(record, "left")[1]
            },

            "right_M_T": {
                "M": get_mt(record, "right")[0],
                "T": get_mt(record, "right")[1]
            },

            "note":
                "M/T are per-view 2D reference points. "
                "They are not a physical cross-view transform."
        },

        "candidate_count": {

            "left": len(left_cs),

            "right": len(right_cs),

            "middle": sum(
                c["view"] == "middle"
                for c in all_candidates
            )
        },

        "candidates": candidate_rows,

        "individual_decodes": individual_results,

        "pair_hypotheses": pair_hypotheses,

        "best_individual": best,

        "stitching_status":
            "disabled_until_validated_left_to_right_geometry_is_available"
    }

    with (
        out_dir / "bridge_report.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=2,
            default=str
        )

    print(
        f"[{sample_dir.name}] "
        f"L={len(left_cs)} "
        f"R={len(right_cs)} "
        f"M={sum(c['view']=='middle' for c in all_candidates)}"
    )

    if best:

        print(
            f"  best individual: "
            f"view={best.get('view')} "
            f"code={best.get('primary_code') or best.get('code')} "
            f"ZXing={best.get('primary_status')} "
            f"corr={best.get('corr')} "
            f"stable={best.get('stable')} "
            f"pass={best.get('primary_accepted')}"
        )

    else:

        print(
            "  No valid candidate results"
        )

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description=__doc__
    )

    ap.add_argument(
        "--samples-root",
        required=True
    )

    ap.add_argument(
        "--samples",
        nargs="+",
        default=["111", "222"]
    )

    ap.add_argument(
        "--decoder",
        default="auto_decode.py"
    )

    ap.add_argument(
        "--out",
        default="bridge_outputs_v4"
    )

    ap.add_argument(
        "--top",
        type=int,
        default=8
    )

    ap.add_argument(
        "--min-score",
        type=float,
        default=0.30
    )

    ap.add_argument(
        "--flip-right",
        choices=(
            "none",
            "horizontal",
            "vertical",
            "both"
        ),
        default="none"
    )

    args = ap.parse_args()

    if zxingcpp is None:

        raise RuntimeError(
            "ZXing is not installed. Run: "
            "python -m pip install zxing-cpp"
        )

    decoder = load_decoder(
        Path(args.decoder)
    )

    root = Path(
        args.samples_root
    )

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    failures = []

    print("=" * 58)
    print("TWO-MIRROR BARCODE BRIDGE V4")
    print("=" * 58)

    print(
        f"Decoder: {args.decoder}"
    )

    print(
        f"ZXing: available"
    )

    print(
        f"Samples: {args.samples}"
    )

    for name in args.samples:

        sample_dir = root / name

        try:

            print("\n" + "=" * 58)

            print(
                f"V4 PROCESSING SAMPLE {name}"
            )

            print("=" * 58)

            process_sample(
                sample_dir,
                out_root / name,
                decoder,
                args
            )

        except Exception as exc:

            failures.append({

                "sample": name,

                "error": str(exc)
            })

            print(
                f"[{name}] ERROR: {exc}"
            )

    if failures:

        with (
            out_root / "batch_errors.json"
        ).open("w", encoding="utf-8") as f:

            json.dump(
                failures,
                f,
                indent=2
            )

        print(
            f"\nCompleted with errors: {failures}"
        )

    else:

        print(
            f"\nV4 completed. Output: "
            f"{out_root.resolve()}"
        )


if __name__ == "__main__":
    main()
