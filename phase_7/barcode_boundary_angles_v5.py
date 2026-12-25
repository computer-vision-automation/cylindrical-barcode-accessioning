
import json
import math
import argparse
from pathlib import Path

# ============================================================
# TWO-MIRROR BARCODE ANGULAR RECONSTRUCTION V5
#
# Reference:
#   Orange boundary = 0 degrees
#   Clockwise       = positive
#
# New physical rig:
#   Mirror size     = 30 x 50 mm
#   Mirror angle    = +/-33.445 degrees
#   Included angle  = 113.11 degrees
#   Camera          = (0, 200) mm
#   Tube centre     = (0, 0) mm
#   Tube radius     = 6.5 mm
#
# Rectified image convention:
#   Left mirror inner edge  = right image edge
#   Right mirror inner edge = left image edge
# ============================================================

MIRROR_WIDTH_MM = 30.0
MIRROR_HEIGHT_MM = 50.0
MIRROR_ANGLE_DEG = 33.445

CAMERA = (0.0, 200.0)
TUBE_CENTRE = (0.0, 0.0)
TUBE_RADIUS_MM = 6.5

LEFT_MIRROR_CENTRE = (-26.0, -15.0)
RIGHT_MIRROR_CENTRE = (26.0, -15.0)

EXPECTED_BARCODE_SPAN_DEG = 115.0

OUTPUT_FILE = "barcode_boundary_angles_v5_report.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_boundary(data, name):
    b = data[name]

    start = b["start_xy"]
    end = b["end_xy"]

    mean_x = (start[0] + end[0]) / 2.0
    mean_y = (start[1] + end[1]) / 2.0

    used = b.get("points_used", 0)
    tested = b.get("points_tested", 0)
    gradient = b.get("median_gradient_strength", 0)

    coverage = used / tested if tested else 0.0
    quality = gradient * coverage

    return {
        "mean_x_px": mean_x,
        "mean_y_px": mean_y,
        "points_used": used,
        "points_tested": tested,
        "gradient": gradient,
        "coverage": coverage,
        "quality": quality
    }


def mirror_geometry(side):
    """
    Return mirror centre and unit direction from
    INNER edge towards OUTER edge.

    Coordinate system:
        +X = right
        +Y = towards camera

    Left mirror: inner edge is on its right.
    Right mirror: inner edge is on its left.
    """

    a = math.radians(MIRROR_ANGLE_DEG)

    if side == "left":
        centre = LEFT_MIRROR_CENTRE
        tangent = (-math.cos(a), math.sin(a))
    else:
        centre = RIGHT_MIRROR_CENTRE
        tangent = (math.cos(a), math.sin(a))

    return centre, tangent


def image_x_to_mirror_point(side, mean_x, image_width):
    """
    Convert rectified horizontal pixel position into
    a physical point on the mirror.

    The horizontal rectified dimension represents
    the physical 30 mm mirror width.
    """

    scale = MIRROR_WIDTH_MM / (image_width - 1)

    if side == "left":
        # Left mirror inner edge is at right image edge
        distance_from_inner = (image_width - 1 - mean_x) * scale
    else:
        # Right mirror inner edge is at left image edge
        distance_from_inner = mean_x * scale

    centre, tangent = mirror_geometry(side)

    # Physical position relative to mirror centre
    offset = distance_from_inner - MIRROR_WIDTH_MM / 2.0

    point = (
        centre[0] + offset * tangent[0],
        centre[1] + offset * tangent[1]
    )

    return {
        "point": point,
        "distance_from_inner_mm": distance_from_inner,
        "scale_px_per_mm": 1.0 / scale
    }


def reflect_camera_across_mirror(side):
    """
    Reflect camera position across the physical mirror line.
    """

    centre, tangent = mirror_geometry(side)

    cx, cy = centre
    tx, ty = tangent
    px, py = CAMERA

    # Projection of camera onto mirror line
    dot = (px - cx) * tx + (py - cy) * ty

    projection = (
        cx + dot * tx,
        cy + dot * ty
    )

    virtual_camera = (
        2.0 * projection[0] - px,
        2.0 * projection[1] - py
    )

    return virtual_camera


def intersect_tube(virtual_camera, mirror_point):
    """
    Trace the straight virtual-camera ray through
    the mirror point and intersect the tube circle.
    """

    vx, vy = virtual_camera
    mx, my = mirror_point

    dx = mx - vx
    dy = my - vy

    cx, cy = TUBE_CENTRE
    r = TUBE_RADIUS_MM

    qx = mx - cx
    qy = my - cy

    A = dx * dx + dy * dy
    B = 2.0 * (qx * dx + qy * dy)
    C = qx * qx + qy * qy - r * r

    discriminant = B * B - 4.0 * A * C

    if discriminant < 0:
        return None

    root = math.sqrt(discriminant)

    t1 = (-B - root) / (2.0 * A)
    t2 = (-B + root) / (2.0 * A)

    valid = [t for t in (t1, t2) if t > 0]

    if not valid:
        return None

    t = min(valid)

    hit = (
        mx + t * dx,
        my + t * dy
    )

    return hit


def clockwise_angle(point):
    """
    0 degrees = camera-facing (+Y).
    Positive angles increase clockwise.

    x = -r sin(theta)
    y =  r cos(theta)
    """

    x = point[0] - TUBE_CENTRE[0]
    y = point[1] - TUBE_CENTRE[1]

    angle = math.degrees(math.atan2(-x, y))

    return angle % 360.0


def analyse_view(side, data, boundary_name):
    image_width = data.get("image_width_px")

    if not image_width or image_width < 2:
        raise ValueError(
            f"Invalid image_width_px in {side} JSON"
        )

    boundary = get_boundary(data, boundary_name)

    mapped = image_x_to_mirror_point(
        side,
        boundary["mean_x_px"],
        image_width
    )

    mirror_point = mapped["point"]

    virtual_camera = reflect_camera_across_mirror(side)

    hit = intersect_tube(
        virtual_camera,
        mirror_point
    )

    result = {
        **boundary,
        "mirror_point_mm": [
            round(mirror_point[0], 4),
            round(mirror_point[1], 4)
        ],
        "distance_from_inner_mm": round(
            mapped["distance_from_inner_mm"], 4
        ),
        "virtual_camera_mm": [
            round(virtual_camera[0], 4),
            round(virtual_camera[1], 4)
        ],
        "tube_surface_point_mm": None,
        "raw_clockwise_angle_deg": None,
        "error": None
    }

    if hit is None:
        result["error"] = "No forward ray intersection with tube"
    else:
        result["tube_surface_point_mm"] = [
            round(hit[0], 4),
            round(hit[1], 4)
        ]

        result["raw_clockwise_angle_deg"] = round(
            clockwise_angle(hit), 4
        )

    return result


def wrapped_difference(angle, reference):
    return (angle - reference) % 360.0


def analyse_boundary(name, left_data, right_data):
    left = analyse_view("left", left_data, name)
    right = analyse_view("right", right_data, name)

    valid = [
        ("left", left),
        ("right", right)
    ]

    valid = [
        item for item in valid
        if item[1]["raw_clockwise_angle_deg"] is not None
    ]

    if not valid:
        selected_side = None
        selected = None
    else:
        selected_side, selected = max(
            valid,
            key=lambda item: item[1]["quality"]
        )

    return {
        "boundary": name,
        "left_mirror": left,
        "right_mirror": right,
        "selected_view": selected_side,
        "selected_raw_angle_deg": (
            selected["raw_clockwise_angle_deg"]
            if selected else None
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description="V5 two-mirror angular barcode reconstruction"
    )

    parser.add_argument("--left-json", required=True)
    parser.add_argument("--right-json", required=True)

    args = parser.parse_args()

    left_data = load_json(args.left_json)
    right_data = load_json(args.right_json)

    print("\n" + "=" * 68)
    print("TWO-MIRROR BARCODE ANGULAR RECONSTRUCTION V5")
    print("=" * 68)

    print("\nPHYSICAL GEOMETRY")
    print(f"Mirror size          : {MIRROR_WIDTH_MM} x {MIRROR_HEIGHT_MM} mm")
    print(f"Mirror face angle    : +/-{MIRROR_ANGLE_DEG} degrees")
    print(f"Included angle       : {2 * MIRROR_ANGLE_DEG:.3f} degrees")
    print(f"Camera position      : {CAMERA}")
    print(f"Tube centre          : {TUBE_CENTRE}")
    print(f"Tube radius          : {TUBE_RADIUS_MM} mm")

    for side, data in [
        ("left", left_data),
        ("right", right_data)
    ]:
        width = data.get("image_width_px")
        height = data.get("image_height_px")

        print(f"\n{side.upper()} MIRROR IMAGE")
        print(f"Dimensions           : {width} x {height} px")

        if width != 300 or height != 500:
            print(
                "WARNING: Expected approximately 300 x 500 px. "
                "Check new mirror calibration."
            )

    # left_boundary = green boundary
    # right_boundary = orange reference boundary

    green = analyse_boundary(
        "left_boundary", left_data, right_data
    )

    orange = analyse_boundary(
        "right_boundary", left_data, right_data
    )

    results = {
        "green": green,
        "orange": orange
    }

    for label, result in [
        ("GREEN BOUNDARY", green),
        ("ORANGE BOUNDARY", orange)
    ]:
        print("\n" + "-" * 68)
        print(label)
        print("-" * 68)

        for side in ("left_mirror", "right_mirror"):
            view = result[side]

            print(f"\n{side.upper().replace('_', ' ')}")
            print(
                f"Mean X               : "
                f"{view['mean_x_px']:.3f} px"
            )
            print(
                f"Mirror point         : "
                f"{view['mirror_point_mm']} mm"
            )
            print(
                f"Distance from inner  : "
                f"{view['distance_from_inner_mm']:.3f} mm"
            )
            print(
                f"Detection quality    : "
                f"{view['quality']:.3f}"
            )

            if view["raw_clockwise_angle_deg"] is None:
                print(f"Ray result           : {view['error']}")
            else:
                print(
                    f"Raw clockwise angle  : "
                    f"{view['raw_clockwise_angle_deg']:.3f} deg"
                )
                print(
                    f"Tube surface point   : "
                    f"{view['tube_surface_point_mm']}"
                )

        print(f"\nSELECTED VIEW: {result['selected_view']}")

        if result["selected_raw_angle_deg"] is not None:
            print(
                f"Selected raw angle   : "
                f"{result['selected_raw_angle_deg']:.3f} deg"
            )

    # Use orange boundary as the zero-degree reference.
    if (
        green["selected_raw_angle_deg"] is not None
        and orange["selected_raw_angle_deg"] is not None
    ):
        orange_reference = orange["selected_raw_angle_deg"]

        green_angle = wrapped_difference(
            green["selected_raw_angle_deg"],
            orange_reference
        )

        orange_angle = 0.0

        results["angular_map"] = {
            "reference": "Orange boundary",
            "direction": "Clockwise",
            "orange_boundary_deg": orange_angle,
            "green_boundary_deg": round(green_angle, 3),
            "barcode_span_deg": round(green_angle, 3),
            "expected_span_deg": EXPECTED_BARCODE_SPAN_DEG,
            "span_difference_deg": round(
                green_angle - EXPECTED_BARCODE_SPAN_DEG, 3
            )
        }

        print("\n" + "=" * 68)
        print("FINAL BARCODE ANGULAR MAP")
        print("=" * 68)

        print("Reference             : ORANGE = 0 degrees")
        print("Direction             : CLOCKWISE")
        print(f"Orange boundary       : {orange_angle:.3f} degrees")
        print(f"Green boundary        : {green_angle:.3f} degrees")
        print(f"Calculated span       : {green_angle:.3f} degrees")
        print(f"Expected approximate  : {EXPECTED_BARCODE_SPAN_DEG:.3f} degrees")
        print(
            f"Difference            : "
            f"{green_angle - EXPECTED_BARCODE_SPAN_DEG:+.3f} degrees"
        )
    else:
        results["angular_map"] = {
            "error": "Both selected boundaries need valid intersections"
        }

        print("\nFINAL ANGULAR MAP UNAVAILABLE")
        print("At least one selected boundary has no valid intersection.")

    report = {
        "version": "V5",
        "geometry": {
            "mirror_width_mm": MIRROR_WIDTH_MM,
            "mirror_height_mm": MIRROR_HEIGHT_MM,
            "mirror_angle_deg": MIRROR_ANGLE_DEG,
            "included_angle_deg": 2 * MIRROR_ANGLE_DEG,
            "camera": CAMERA,
            "tube_centre": TUBE_CENTRE,
            "tube_radius_mm": TUBE_RADIUS_MM
        },
        "results": results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nReport saved:")
    print(Path(OUTPUT_FILE).resolve())
    print("=" * 68)


if __name__ == "__main__":
    main()
