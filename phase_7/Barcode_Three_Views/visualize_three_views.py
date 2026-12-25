"""Render barcode reconstruction results on original photos. Run with --help for paths."""
import hashlib
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.lines import Line2D

STYLE = {
    "blue": ("Blue zero edge", "#32aaff"),
    "green": ("Green edge", "#7ded77"),
    "limit": ("Visible patch limit", "#ffbf47"),
    "unknown": ("Unidentified edge", "#df94ff"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def degrees(value):
    return "Unresolved" if value is None else f"{value:.2f}°"


# One manually reviewed scanline per original photograph. Coordinates in source pixels.
# Fields: SHA256, y, tube left/right silhouette, blue edge x, green edge x.
REVIEW = {'0': ('b7a5eae58cf54dc07bb61ae8c2bd8c7264e67d7bc58dee6c3e38ee8ce8ac18f8', 880, 894, 988, 953, None), '02': ('f3b5780aa7aad9f63222e38f7882432aeae0b94ab5937a58f32f3a0c815338c4', 880, 907, 1001, 963, None), '180': ('53c6d96a5797cb8e6b035614ade1de27186739faab76de481530009a6d4f248a', 880, 904, 989, None, 974), '360': ('25ee73213a1a5c5faa5a4b500ed0288ea83458bc4442efc24f9249e725a51edc', 880, 896, 989, None, 907), '90': ('f75e4564982b131fde40bbf3e66c8b657b97614a60f0b595a2add6dde9cd7a02', 880, None, None, None, None)}


def middle_panel(ax, full, image, photo, root, sample, custom):
    rec = root / f"calibration_{sample}" / sample / "calibration_record.json"
    roi = read(rec).get("middle_tube_roi_photo_px_xywh") if rec.exists() else None
    ax.axis("off")
    ax.set_title("Middle • direct camera")
    if not roi:
        ax.text(.05,.5,"No direct-view crop recorded",transform=ax.transAxes)
        return "Direct view: missing crop"
    x,y,w,h = roi
    ax.imshow(image)
    ax.set_xlim(x,x+w)
    ax.set_ylim(y+h,y)
    row = custom.get(sample, REVIEW.get(sample))
    if not row or row[0] != hashlib.sha256(photo.read_bytes()).hexdigest():
        return "Direct view: requires reviewed silhouette and edge positions"
    _, height, left, right, blue, green = row
    if left is None or right is None:
        return "Direct view: no identifiable barcode boundary"
    if not (0 <= left < right < image.width and 0 <= height < image.height):
        raise ValueError("Invalid direct-view scanline or silhouette")
    ax.plot([left,right],[height,height],color="white",alpha=.6,lw=.8)
    measured={}
    for name,u in (("blue",blue),("green",green)):
        if u is None:
            continue
        # Orthographic circular cross-section: lateral displacement / radius = sin(angle).
        # Clockwise from above moves left in this direct camera frame.
        ratio=(left+right-2*u)/(right-left)
        if abs(ratio)>=.95:
            continue
        measured[name]=math.degrees(math.asin(ratio))
        for panel in (ax,full):
            panel.scatter([u],[height],s=30,color=STYLE[name][1],edgecolors="black",linewidths=.6)
    angles=", ".join(f"{k} {v:+.0f}°" for k,v in measured.items())
    label="Direct camera (front = 0°, clockwise positive): "+(angles or "no reliable interior edge")
    if len(measured)==2:
        label+=f"   |   direct blue-to-green span {(measured['green']-measured['blue'])%360:.0f}°"
    return label


def plot_sample(root, dest, sample, result, angles_dir, custom):
    photo = root / (sample + ".jpg")
    with Image.open(photo) as source:
        image = source.convert("RGB")
    span = result["model_median_span_deg"][sample]
    reference = result.get("independent_reference_deg")
    models = result["per_model_per_sample"]
    fig = plt.figure(figsize=(12, max(8, 6.5 + .3*len(models))), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[2, 1.3, .75])
    full = fig.add_subplot(grid[0, :])
    full.imshow(image)
    full.axis("off")
    full.set_title(f"Capture {sample}   |   Mirror-pair clockwise span: {degrees(span)}", weight="bold")
    used = set()
    try:
        for i, side in enumerate(("left", "right")):
            ax = fig.add_subplot(grid[1, 2*i])
            ax.set_title(side.title() + " mirror")
            ax.axis("off")
            path = angles_dir / sample / f"{side}_angles.json"
            if not path.exists():
                ax.text(.5,.5,"Mirror result file missing",ha="center",transform=ax.transAxes)
                continue
            view = read(path)
            corners = view.get("audit", {}).get("photo_corners", [])
            points = {}
            for row in view.get("samples", []):
                xy = row.get("original_px")
                if not xy or not all(math.isfinite(v) for v in xy):
                    continue
                name = row["boundary"]
                kind = {"orange":"blue","blue":"blue","green":"green"}.get(name,
                        "limit" if name.startswith("limit") else "unknown")
                points.setdefault(kind, []).append(xy)
            bounds = corners or [p for group in points.values() for p in group]
            if not bounds:
                ax.text(.5,.5,view.get("error","No mirror coordinates"),ha="center",wrap=True,transform=ax.transAxes)
                continue
            ax.imshow(image)
            xs, ys = zip(*bounds)
            ax.set_xlim(min(xs)-12,max(xs)+12)
            ax.set_ylim(max(ys)+12,min(ys)-12)
            for kind, pts in points.items():
                used.add(kind)
                xs,ys = zip(*pts)
                for panel in (full,ax):
                    panel.scatter(xs,ys,s=4,c=STYLE[kind][1],linewidths=0)
            if not points:
                ax.set_xlabel("No detected boundary samples")
                ax.set_title(side.title()+" mirror • no detected samples")
        direct = middle_panel(fig.add_subplot(grid[1,1]),full,image,photo,root,sample,custom)
        if used:
            handles = [Line2D([],[],marker="o",linestyle="",color=color,label=label)
                       for kind,(label,color) in STYLE.items() if kind in used]
            full.legend(handles=handles,loc="lower left",fontsize=8)
        info = fig.add_subplot(grid[2, :])
        info.axis("off")
        lines = [f"Physical reference: {degrees(reference)}" if reference is not None else "Physical reference unavailable"]
        lines.insert(0,direct)
        if span is not None and reference is not None:
            lines.append(f"Difference from reference: {span-reference:+.2f}°")
        lines.extend(f"{model.replace('_',' ')}: {degrees(by_sample.get(sample,{}).get('blue_to_green_deg'))}"
                     for model,by_sample in models.items())
        info.text(.03,.98,"\n".join(lines),va="top",fontsize=11,transform=info.transAxes)
        print(f"{sample}: {direct}")
        output = dest / f"{sample}_barcode_result.jpg"
        fig.savefig(output,dpi=180,pil_kwargs={"quality":94})
        print(output)
    finally:
        plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("sample_proto"),help="folder containing original JPGs")
    cli.add_argument("--results",type=Path,default=Path("clockwise_results.json"))
    cli.add_argument("--angles-dir",type=Path,help="folder of per-capture mirror JSONs")
    cli.add_argument("--output",type=Path,help="destination folder for visual JPGs")
    cli.add_argument("--sample",help="one capture identifier; default is all results")
    cli.add_argument("--direct-review",type=Path,help="Optional JSON mapping sample to [photo SHA256, y, tube left x, tube right x, blue x or null, green x or null]")
    args = cli.parse_args()
    custom = read(args.direct_review) if args.direct_review else {}
    if not args.results.is_file():
        cli.error(f"Cannot find {args.results}. Use --results to specify the clockwise results JSON.")
    result = read(args.results)
    identifiers = result["model_median_span_deg"]
    if args.sample is not None and args.sample not in identifiers:
        cli.error("Available samples: "+", ".join(identifiers))
    dest = args.output or args.root/"visual_results_three_views"
    dest.mkdir(parents=True,exist_ok=True)
    failed = False
    for sample in ([args.sample] if args.sample is not None else identifiers):
        try:
            plot_sample(args.root,dest,sample,result,args.angles_dir or args.root/"angular_reconstruction_output",custom)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Capture {sample} failed: {exc}")
            failed = True
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
