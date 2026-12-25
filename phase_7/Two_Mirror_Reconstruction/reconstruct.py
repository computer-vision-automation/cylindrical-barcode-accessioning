"""Post-process V5 mirror calibration. Units: mm in the horizontal cross section."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

SIDES = ("left", "right")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def project(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    check(np.all(abs(q[:, 2]) > 1e-10), "point at infinity")
    return q[:, :2] / q[:, 2, None]


def validate(rec, side, size):
    w, h = size
    glass = rec["mirror_visible_glass_mm"]
    scale = rec["px_per_mm"]
    check([glass["width"], glass["height"]] == [30, 50], "unexpected mirror dimensions")
    check((w,h) == tuple(rec["rectified_size_px"][k] for k in ("width","height"))
          == (round(30*scale), round(50*scale)), "raster size or scale mismatch")
    g = rec["physical_setup_geometry"]
    check(abs(g["included_mirror_angle_deg_nominal"]-113.11)<0.01 and
          abs(2*g["mirror_face_angle_deg_nominal_each"]+113.11-180)<0.01, "unexpected template angle")
    check(g["hinge_edge_in_rectified_image"][side].startswith("right edge" if side=="left" else "left edge"), "hinge metadata mismatch")
    mirrors = rec["mirrors"]
    corners = [np.array(mirrors[v]["corners_photo_px_TL_TR_BR_BL"], float) for v in SIDES]
    check(corners[0][:,0].max()<corners[1][:,0].min(), "mirror assignments overlap or are reversed")
    c = corners[SIDES.index(side)]
    check(c[0,0]<c[1,0] and c[3,0]<c[2,0] and c[0,1]<c[3,1] and c[1,1]<c[2,1], "corner order mismatch")
    m = mirrors[side]
    H, I = [np.array(m[k]) for k in ("homography_photo_to_rectified","homography_rectified_to_photo")]
    dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    err = np.linalg.norm(project(H,c)-dst,axis=1).max()
    check(err<0.1 and np.max(abs(project(I,dst)-c))<0.1,"homography mismatch")
    return I, dict(corner_residual_px=err, mm_per_pixel=[30/(w-1),50/(h-1)], hinge=g["hinge_edge_in_rectified_image"][side],
                   photo_corners=c.tolist(), source_dimensions=rec["image_size_px"], calibration_scale=scale)


def angle(p):
    return float(np.degrees(np.arctan2(p[0],p[1]))%360)


def trace(u,w,g,side,face_delta=0,centre_dx=0,radius_delta=0,camera_dx=0):
    sign = -1 if side=="left" else 1
    a = np.radians(g["mirror_face_angle_deg_nominal_each"]+face_delta)
    t = np.array([sign*np.cos(a),np.sin(a)])  # from inner to outer; angle from horizontal
    n = np.array([-t[1],t[0]])
    centre = np.array(g[side+"_mirror_centre_mm_assumed"])+[centre_dx,0]
    camera = np.array(g["camera_position_mm_assumed"])+[camera_dx,0]
    origin = np.array(g["tube_centre_position_mm_assumed"])
    radius = g["tube_radius_mm"]+radius_delta
    hinge = (1-u/(w-1) if side=="left" else u/(w-1))*30
    p = centre+(hinge-15)*t
    virtual = camera-2*n*np.dot(camera-centre,n)
    d = p-virtual
    d /= np.linalg.norm(d)
    off = p-origin
    b = np.dot(off,d)
    disc = b*b-np.dot(off,off)+radius**2
    out = dict(mirror_xy_mm=p.tolist(),hinge_mm=hinge, geometric_validity="ray misses tube",
               surface_xy_mm=None,angle_deg=None,angular_uncertainty_deg=None)
    if disc <= 0:
        return out
    dist = -b-np.sqrt(disc)  # first entry AFTER reflection; far wall is hidden
    if dist<=0 or np.dot(camera-p,n)*np.dot(origin-p,n)<=0:
        out["geometric_validity"]="behind mirror or wrong reflecting face"
        return out
    hit = p+dist*d
    out.update(geometric_validity="nominal first hit",surface_xy_mm=hit.tolist(),angle_deg=angle(hit-origin))
    return out


def detect(rgb,band,yr):
    # V4's per-row local gradient search and robust line fit. Preserve actual
    # observations, reject weak/ambiguous fits and refine the gradient peak.
    lo,hi=band
    y0,y1=yr
    check(0<=lo<hi<rgb.shape[1]-1 and 0<=y0<y1<=rgb.shape[0], "ROI outside image")
    gray=rgb.mean(axis=2)
    grad=abs(np.diff(gaussian_filter(gray,(2,1)),axis=1))
    obs=[]
    for y in range(y0,y1):
        k=lo+int(np.argmax(grad[y,lo:hi+1]))
        if k in (lo,hi):
            continue
        l,m,r=grad[y,k-1:k+2]
        shift=(l-r)/(2*(l-2*m+r)) if l-2*m+r < -1e-8 else 0
        obs.append([k+.5+shift,y,m])
    if len(obs)<10:
        return [], {"reason":"insufficient interior peaks"}
    x,y,s=np.array(obs).T
    keep=s>=max(2,np.percentile(s,25))
    for _ in range(3):
        if keep.sum()<10:
            return [],{"reason":"insufficient strong inliers"}
        residual=x-np.polyval(np.polyfit(y[keep],x[keep],1),y)
        keep &= abs(residual)<=max(1.25,3*float(np.median(abs(residual[keep]))))
    quality=dict(inlier_fraction=float(keep.sum()/(y1-y0)), points_tested=y1-y0,
                 median_gradient=float(np.median(s)),method="local intensity gradient, grey levels/pixel")
    if keep.sum()<10 or quality["inlier_fraction"]<.25:
        quality["reason"]="weak row support"
        return [],quality
    return np.array(obs)[keep].tolist(),quality


def aperture(g,side):
    """Forward visibility test at 0.1 degree bin centres, finite glass, first wall."""
    a=np.radians(g["mirror_face_angle_deg_nominal_each"])
    t=np.array([(-1 if side=="left" else 1)*np.cos(a),np.sin(a)])
    n=np.array([-t[1],t[0]])
    m=np.array(g[side+"_mirror_centre_mm_assumed"])
    c=np.array(g["camera_position_mm_assumed"])
    o=np.array(g["tube_centre_position_mm_assumed"])
    v=c-2*n*np.dot(c-m,n)
    theta=np.radians((np.arange(3600)+.5)/10)
    normals=np.column_stack((np.sin(theta),np.cos(theta)))
    q=o+g["tube_radius_mm"]*normals
    with np.errstate(divide="ignore",invalid="ignore"):
        k=np.dot(m-v,n)/((q-v)@n)
        points=v+k[:,None]*(q-v)
    return (k>0)&(k<1)&(abs((points-m)@t)<=15)&(np.sum((v-q)*normals,axis=1)>0)


def parts(mask):
    # Half-open intervals at plotting-grid resolution, split at camera zero.
    trans=np.flatnonzero(np.diff(np.r_[0,mask,0]))
    return (trans.reshape(-1,2)/10).tolist()


def arc(a,b):
    # Select arc by tracing an interior point elsewhere; this routine makes a
    # directed interval and does not assume a barcode length.
    grid=(np.arange(3600)+.5)/10
    return (grid-a)%360 < (b-a)%360


def median_angle(vals):
    if not vals: return None
    base=vals[0]
    return float((base+np.median((np.asarray(vals)-base+180)%360-180))%360)


def process(root,out,s,side,rec,cfg):
    raw=root/f"calibration_{s}"/s/f"{side}_mirror_rectified_raw.png"
    im=Image.open(raw).convert("RGB")
    w,h=im.size
    I,audit=validate(rec,side,im.size)
    g=dict(rec["physical_setup_geometry"])
    g.update(cfg.get("measured_geometry_overrides",{}))
    digest=hashlib.sha256(raw.read_bytes()).hexdigest()
    check(cfg.get("sha256")==digest,"image has no matching reviewed ROI; review and update configuration")
    rgb=np.asarray(im,dtype=float)
    # Independent image-content check of which source patch produced this raster.
    source=Image.open(root/(s+".jpg")).convert("RGB")
    sw,sh=source.size
    check([sw,sh]==[rec["image_size_px"][k] for k in ("width","height")],"original size mismatch")
    yy,xx=np.mgrid[6:h-6:8,6:w-6:8]
    xy=project(I,np.column_stack((xx.ravel(),yy.ravel())))
    original=np.asarray(source.convert("L"),float)
    predicted=map_coordinates(original,[xy[:,1],xy[:,0]],order=1)
    measured=np.asarray(im.convert("L"),float)[yy,xx].ravel()
    audit["original_to_raw_mean_abs_gray_error"]=float(np.mean(abs(predicted-measured)))
    check(audit["original_to_raw_mean_abs_gray_error"]<4,"raw image inconsistent with original and H")
    audit["used_geometry"]=g
    audit["nominal_mirror_aperture_deg"]=parts(aperture(g,side))
    audit["implied_inner_gap_mm"]=float(g["right_mirror_centre_mm_assumed"][0]-g["left_mirror_centre_mm_assumed"][0]-30*np.cos(np.radians(g["mirror_face_angle_deg_nominal_each"])))

    audit["predicted_tube_columns"]=[i for i in range(w) if trace(i,w,g,side)["angle_deg"] is not None]
    cols=audit.pop("predicted_tube_columns")
    audit["predicted_silhouette_px"]=[min(cols),max(cols)] if cols else None
    audit["observed_silhouette_px_approx"]=cfg["silhouette"]
    audit["silhouette_residual_px"]=None if not cols else (np.array([min(cols),max(cols)])-cfg["silhouette"]).tolist()
    overlay=im.copy()
    draw=ImageDraw.Draw(overlay)
    detections={}
    samples=[]
    stats={}
    for edge in cfg["edges"]:
        label,lo,hi=edge
        obs,q=detect(rgb,[lo,hi],cfg["rows"])
        detections[label]=dict(band=[lo,hi],quality=q,observations=obs)
        vals=[]
        stress={}
        for u,y,strength in obs:
            p=trace(u,w,g,side)
            photo=project(I,np.array([[u,y]]))[0]
            item=dict(sample=s,mirror=side,boundary=label,original_px=photo.tolist(),rectified_px=[u,y],
                      mirror_from_top_mm=y*50/(h-1),gradient=strength,detection_quality=q["inlier_fraction"],**p)
            samples.append(item)
            draw.point((round(u),int(y)),fill={"orange":"orange","green":"lime"}.get(label,"cyan"))
            if p["angle_deg"] is None: continue
            vals.append(p["angle_deg"])
            for name,kw,du in [('face_1deg',{'face_delta':1},0),('centre_x_1mm',{'centre_dx':1},0),
                                ('camera_x_1mm',{'camera_dx':1},0),('radius_0.25mm',{'radius_delta':.25},0),
                                ('pixel_1px',{},1)]:
                for sign in (-1,1):
                    hit=trace(u+du*sign,w,g,side,**{k:v*sign for k,v in kw.items()})
                    group=stress.setdefault(name,dict(misses=0,max_abs_change_deg=0.))
                    if hit['angle_deg'] is None: group['misses']+=1
                    else: group['max_abs_change_deg']=max(group['max_abs_change_deg'],abs((hit['angle_deg']-p['angle_deg']+180)%360-180))
        mid=median_angle(vals)
        stats[label]=dict(n=len(obs),hits=len(vals),nominal_median_deg=mid,
                          row_spread_p05_p95_about_median_deg=np.percentile((np.array(vals)-mid+180)%360-180,[5,95]).tolist() if vals else None,
                          sensitivity_scenarios=stress)
    for idx,(label,item) in enumerate(detections.items()):
        color={"orange":"orange","green":"lime"}.get(label,"cyan")
        draw.text((5,5+15*idx),f"{label}: {len(item['observations'])} rows",fill=color,stroke_width=1,stroke_fill="black")
    overlay.save(out/f"{side}_overlay.png")
    write(out/f"{side}_detections.json",dict(sample=s,mirror=side,image_size=[w,h],review=cfg,edges=detections))
    mask=None
    if len(stats)==2 and all(v['n'] and v['hits']==v['n'] for v in stats.values()):
        a,b=[v['nominal_median_deg'] for v in stats.values()]
        us=[np.median(np.array(e['observations'])[:,0]) for e in detections.values()]
        middle=trace(np.mean(us),w,g,side)['angle_deg']
        if middle is not None:
            mask=arc(a,b) if (middle-a)%360<(b-a)%360 else arc(b,a)
    if not cfg['edges'] and cfg.get('no_label_visible'): mask=np.zeros(3600,bool)
    result=dict(sample=s,mirror=side,audit=audit,edges=stats,samples=samples,
                nominal_visible_barcode_intervals_deg=None if mask is None else parts(mask))
    write(out/f"{side}_angles.json",result)
    return result,mask


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--review",type=Path,default=Path(__file__).with_name("review.json"))
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    root=args.root
    review=json.loads(args.review.read_text())
    dest=args.output or root/"angular_reconstruction_output"
    dest.mkdir(parents=True,exist_ok=True)
    assert [angle(np.array(p)) for p in [(0,1),(1,0),(0,-1),(-1,0)]]==[0,90,180,270]
    results={}
    rows=[]
    report=["Nominal camera-frame diagnostics; physical accuracy unverified.","Silhouette comparison: predicted and approximate visually observed columns at label height."]
    fig,axes=plt.subplots(len(review),1,figsize=(9,2*len(review)),squeeze=False)
    records={p.parent.name:p for p in root.glob("calibration_*/*/calibration_record.json")}
    for i,s in enumerate(dict.fromkeys([*review,*records])):
        folder=dest/s
        folder.mkdir(exist_ok=True)
        masks={}
        views={}
        for v in SIDES:
            try:
                rec=json.loads(records[s].read_text())
                views[v],masks[v]=process(root,folder,s,v,rec,review[s][v])
            except (ValueError,OSError,KeyError,TypeError,IndexError,np.linalg.LinAlgError) as e:
                views[v]={"sample":s,"mirror":v,"error":str(e)}
                masks[v]=None
                for suffix in ("angles","detections"): write(folder/f"{v}_{suffix}.json",views[v])
            view=views[v]
            rows.extend(view.get("samples",[]))
            report.append(f"{s} {v}: "+str(view.get("error") or {k:view["audit"][k] for k in ("predicted_silhouette_px","observed_silhouette_px_approx","silhouette_residual_px","corner_residual_px")}))
        l,r=masks.values()
        merged=None
        if l is not None and r is not None:
            merged={k:parts(m) for k,m in dict(left_only=l&~r,right_only=r&~l,overlap=l&r,combined=l|r,
                                                outside_observed_barcode=~(l|r)).items()}
        def pooled(label):
            return median_angle([v["edges"][label]["nominal_median_deg"] for v in views.values()
                         if v.get("edges",{}).get(label,{}).get("nominal_median_deg") is not None])
        o,g=pooled("orange"),pooled("green")
        results[s]=dict(views=views,nominal_grid_deg=.1,nominal_merge=merged,nominal_orange_deg=o,nominal_green_deg=g,
                        nominal_clockwise_span_deg=None if o is None or g is None else (g-o)%360,
                        validated_coverage_deg=None,validated_span_deg=None)
        if all("audit" in v for v in views.values()):
            al,ar=[aperture(views[v]["audit"]["used_geometry"],v) for v in SIDES]
            results[s]["nominal_surface_visibility_deg"]={k:parts(m) for k,m in
                dict(left=al,right=ar,overlap=al&ar,neither=~(al|ar)).items()}
        if i<len(axes):
            ax=axes[i,0]
            for j,(v,mask) in enumerate(masks.items()):
                if mask is None: ax.text(2,j,v+" extent unresolved",va="center")
                else:
                    for start,end in parts(mask): ax.barh(j,end-start,left=start,color=["steelblue","darkorange"][j])
            ax.set(xlim=(0,360),ylim=(-.6,1.6),yticks=[0,1],yticklabels=SIDES,title=f"Sample {s} | nominal visible barcode (blank = no observed label)")
            ax.set_xticks(np.arange(0,361,45));ax.grid(axis="x",alpha=.3)
    fig.supxlabel("Clockwise degrees from camera-facing direction");fig.tight_layout();fig.savefig(dest/"coverage.png");plt.close(fig)
    write(dest/"combined.json",results)
    with (dest/"samples.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["sample","mirror","boundary","angle_deg"])
        writer.writeheader();writer.writerows(rows)
    summary=["Camera frame +Y forward, +X right. Orange defines object zero; alignment with camera zero needs independent verification per pose. No per-mirror offsets.",
             "Each raw gradient inlier maps through inverse H to original pixels. Across glass use 30*u/(W-1); reverse the hinge distance on left. For unit normal n reflect camera C to V=C-2n((C-M) dot n). From glass P trace d=unit(P-V). The nearest positive entry solves |P+t*d-O|^2=R^2. Clockwise angle = atan2(hit.x-O.x,hit.y-O.y).",
             "Intervals connect two local limits of one visually contiguous patch. Cyan denotes a visibility limit, not a named edge. Coverage complement is outside observed barcode; it includes non-barcode surface. Unresolved intervals stay null. Empty intervals denote a visually blank view. No union across captures.",
             "Scenario shifts in JSON are one-at-a-time stress tests, not error bars. Row spread reflects edge variation. Homography residual measures self-consistency. Quantitative accuracy requires independent measured camera, mirror endpoints, tube pose/radius, silhouette and known marker validation; lens distortion, mirror glass offset, nonvertical axes and occlusion are unmodelled."]
    for s,res in results.items():
        summary.append(f"{s}: nominal orange={res['nominal_orange_deg']}, green={res['nominal_green_deg']}, span={res['nominal_clockwise_span_deg']}; intervals={res['nominal_merge']}")
    (dest/"approach_and_results.txt").write_text("\n".join(summary),encoding="utf8")
    (dest/"validation.txt").write_text("\n".join(report+summary),encoding="utf8")
    print("\n".join(report+summary))
if __name__=="__main__": main()
