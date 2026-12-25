"""Render barcode reconstruction results on original photos. Run with --help for paths."""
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


def plot_sample(root, dest, sample, result, angles_dir):
    photo = root / (sample + ".jpg")
    with Image.open(photo) as source:
        image = source.convert("RGB")
    span = result["model_median_span_deg"][sample]
    reference = result.get("independent_reference_deg")
    models = result["per_model_per_sample"]
    fig = plt.figure(figsize=(12, max(8, 6.5 + .3*len(models))), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[2, 1.3, .75])
    full = fig.add_subplot(grid[0, :])
    full.imshow(image)
    full.axis("off")
    full.set_title(f"Capture {sample}   |   Clockwise barcode span: {degrees(span)}", weight="bold")
    used = set()
    try:
        for i, side in enumerate(("left", "right")):
            ax = fig.add_subplot(grid[1, i])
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
        if used:
            handles = [Line2D([],[],marker="o",linestyle="",color=color,label=label)
                       for kind,(label,color) in STYLE.items() if kind in used]
            full.legend(handles=handles,loc="lower left",fontsize=8)
        info = fig.add_subplot(grid[2, :])
        info.axis("off")
        lines = [f"Physical reference: {degrees(reference)}" if reference is not None else "Physical reference unavailable"]
        if span is not None and reference is not None:
            lines.append(f"Difference from reference: {span-reference:+.2f}°")
        lines.extend(f"{model.replace('_',' ')}: {degrees(by_sample.get(sample,{}).get('blue_to_green_deg'))}"
                     for model,by_sample in models.items())
        info.text(.03,.98,"\n".join(lines),va="top",fontsize=11,transform=info.transAxes)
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
    args = cli.parse_args()
    if not args.results.is_file():
        cli.error(f"Cannot find {args.results}. Use --results to specify the clockwise results JSON.")
    result = read(args.results)
    identifiers = result["model_median_span_deg"]
    if args.sample is not None and args.sample not in identifiers:
        cli.error("Available samples: "+", ".join(identifiers))
    dest = args.output or args.root/"visual_results"
    dest.mkdir(parents=True,exist_ok=True)
    failed = False
    for sample in ([args.sample] if args.sample is not None else identifiers):
        try:
            plot_sample(args.root,dest,sample,result,args.angles_dir or args.root/"angular_reconstruction_output")
        except (OSError, ValueError, KeyError) as exc:
            print(f"Capture {sample} failed: {exc}")
            failed = True
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
