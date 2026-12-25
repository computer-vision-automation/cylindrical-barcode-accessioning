"""Analyze reviewed printed endpoints with the individual V5 homographies."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter

here=Path(__file__).resolve().parent
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('--root',type=Path,default=Path('sample_proto_2_individual'))
cli.add_argument('--output',type=Path,default=here/'results')
cli.add_argument('--circumference',type=float,default=40)
args=cli.parse_args()
out=args.output
out.mkdir(exist_ok=True,parents=True)
radius=args.circumference/(2*np.pi)
with (here/'review.csv').open() as f:
    reviews=list(csv.DictReader(f))

def write_csv(name, rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def project(H,x,y):
    q=H@[x,y,1]
    return q[:2]/q[2]

def homography(corners):
    equations=[]
    target=[]
    for (x,y),(u,v) in zip(corners,[(0,0),(299,0),(299,499),(0,499)]):
        equations.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        target.extend([u,v])
    return np.r_[np.linalg.solve(equations,target),1].reshape(3,3)

def trace(key,u,g):
    """Unit direction from virtual camera through finite mirror. First visible wall only."""
    sign=-1 if key=='L' else 1
    side='left' if sign==-1 else 'right'
    a=np.radians(g['mirror_face_angle_deg_nominal_each'])
    t=np.array([sign*np.cos(a),np.sin(a)])
    n=np.array([-t[1],t[0]])
    centre=np.array(g[side+'_mirror_centre_mm_assumed'])
    camera=np.array(g['camera_position_mm_assumed'])
    pupil=camera-2*n*np.dot(camera-centre,n)
    point=centre+sign*(u/299-.5)*30*t
    d=point-pupil
    d/=np.linalg.norm(d)
    b=point@d
    disc=b*b-point@point+radius**2
    theta=None
    if 0<=u<=299 and disc>0 and -b>np.sqrt(disc):
        hit=point+(-b-np.sqrt(disc))*d
        theta=float(np.degrees(np.arctan2(-hit[0],hit[1]))%360)
    return pupil,theta

def local_angle(key,q,pupil):
    # Normalize by observed tangent limits to reduce lateral registration error.
    # Local pinhole approximation assumes a circular tube and near-centred view.
    distance=np.linalg.norm(pupil)
    delta=np.arctan(q*np.tan(np.arcsin(radius/distance)))
    offset=np.arcsin(distance*np.sin(delta)/radius)-delta
    return float(np.degrees(np.arctan2(-pupil[0],pupil[1])+(-offset if key=='D' else offset))%360)

def median_deg(values):
    if not values:return None
    return float((values[0]+np.median((np.array(values)-values[0]+180)%360-180))%360)

def show(v):
    return 'unresolved' if v is None else f'{v:.1f}°'

def track(gray,x,y,polarity):
    for v in range(y-53,y+22):
        idx=np.arange(x-6,x+7)
        scores=polarity*(gray[v,idx+2]-gray[v,idx-2])
        k=scores.argmax()
        if 0<k<len(idx)-1 and scores[k]>=25:
            yield int(idx[k]),v,float(scores[k])

summary=[]
samples=[]
audit=[]
for row in reviews:
    s=row['id']
    path=args.root/(s+'.jpg')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:
        raise ValueError('Reviewed source mismatch '+s)
    folder=args.root/('calibration_'+s)/s
    record=folder/'calibration_record.json'
    estimated=not record.exists()
    if estimated:
        if s!='180':raise FileNotFoundError(record)
        g=json.loads((args.root/'calibration_170/170/calibration_record.json').read_text())['physical_setup_geometry']
        corners=json.loads((here/'estimated_180.json').read_text())
        H={k:homography(v) for k,v in corners.items()}
    else:
        rec=json.loads(record.read_text())
        g=rec['physical_setup_geometry']
        assert g['camera_position_mm_assumed']==[0,180] and rec['px_per_mm']==10
        assert rec['mirror_visible_glass_mm']=={'width':30,'height':50}
        H={}
        for k,side in [('L','left'),('R','right')]:
            m=rec['mirrors'][side]
            H[k]=np.array(m['homography_photo_to_rectified'])
            corners=np.array(m['corners_photo_px_TL_TR_BR_BL'])
            error=max(np.linalg.norm(project(H[k],*p)-q) for p,q in zip(corners,[(0,0),(299,0),(299,499),(0,499)]))
            assert error<.1 and Image.open(folder/(side+'_mirror_rectified_raw.png')).size==(300,500)
            audit.append(dict(sample=s,mirror=side,max_corner_residual_px=error))
    image=Image.open(path).convert('RGB')
    gray=gaussian_filter(np.asarray(image.convert('L'),float),.85)
    y=int(row['y'])
    fig,axes=plt.subplots(1,3,figsize=(10,5.6),facecolor='#f6f5f0')
    fig.subplots_adjust(left=.035,right=.965,top=.79,bottom=.25,wspace=.11)
    edges={}
    for key,ax,title in zip('LDR',axes,['Left mirror','Direct camera','Right mirror']):
        left,right=[int(row[key+v]) for v in ('min','max')]
        mid=(left+right)/2
        ax.imshow(image)
        ax.set(xlim=(mid-105,mid+105),ylim=(y+146,y-141))
        ax.axis('off')
        ax.set_title(title,weight='bold')
        ax.scatter([left,right],[y,y],marker='|',s=85,c='#ffcb3d')
        labels=[]
        for edge,color in [('blue','#1bc5ff'),('green','#43ff8b')]:
            if not row.get(key+edge):continue
            seed=int(row[key+edge])
            polarity=1 if (key=='D')==(edge=='green') else -1
            vals=[]
            for u,v,quality in track(gray,seed,y,polarity):
                raw=None
                if key=='D':
                    px,py=u,v
                    lo,hi=left,right
                    pupil=np.array([0.,180.])
                else:
                    px,py=project(H[key],u,v)
                    lo,hi=[project(H[key],x,v)[0] for x in (left,right)]
                    pupil,raw=trace(key,px,g)
                q=(2*px-lo-hi)/(hi-lo)
                theta=local_angle(key,q,pupil) if abs(q)<.92 and (key=='D' or (0<=px<=299 and 0<=py<=499)) else None
                if theta is not None:vals.append(theta)
                samples.append(dict(sample=s,view=key,edge=edge,x=u,y=v,view_x=px,view_y=py,contrast=quality,nominal_mirror_deg=raw,local_deg=theta))
                ax.scatter(u,v,s=5,c=color if theta is not None else 'grey',linewidths=0)
            angle=median_deg(vals) if len(vals)>=8 else None
            if angle is not None:edges.setdefault(edge,[]).append(angle)
            labels.append(edge.title()+' '+show(angle))
            ax.scatter(seed,y,facecolors='none',edgecolors=color,s=65)
        ax.text(.5,-.07,'  '.join(labels) or 'No clear interior endpoint',ha='center',transform=ax.transAxes,fontsize=9)
    blue=median_deg(edges.get('blue',[]))
    green=median_deg(edges.get('green',[]))
    arc=(green-blue)%360 if blue is not None and green is not None else None
    short=min(arc,360-arc) if arc is not None else None
    summary.append(dict(capture=s,calibration='estimated corners' if estimated else 'individual',blue=blue,green=green,clockwise=arc,short_arc=short))
    fig.text(.05,.92,'Capture '+s+'    /    '+('Estimated corners' if estimated else 'Individual calibration'),weight='bold',fontsize=17)
    fig.text(.05,.85,'Printed bar endpoints • approximate angles clockwise from camera front',fontsize=11)
    fig.text(.05,.105,f'Clockwise blue to green   {show(arc)}       Shorter arc   {show(short)}',fontsize=13,weight='bold')
    fig.text(.05,.045,'Gold ticks show estimated outlines. Rings show search centres. Grey samples were excluded.',fontsize=10)
    fig.savefig(out/(s+'.jpg'),dpi=145,pil_kwargs={'quality':93})
    plt.close(fig)
    print(s,show(blue),show(green),show(short))
write_csv('samples.csv',samples)
write_csv('audit.csv',audit)
# Only now use nominal sample positions as comparison values.
fig,ax=plt.subplots(figsize=(8,5))
for key in ('blue','green'):
    pairs=[]
    for r in summary:
        rot=None if r[key] is None else (summary[0][key]-r[key]+180)%360-180
        if rot is not None and rot < -90:rot+=360
        r[key+'_decreasing_rotation']=rot
        if rot is not None and r['calibration']=='individual':
            pairs.append([int(r['capture']),rot])
    x,z=np.array(pairs).T
    errors=(z-x)[x!=0]
    print(key,len(errors),np.mean(abs(errors)),np.sqrt(np.mean(errors**2)))
    ax.plot(x,z,'o',label=key+' endpoint',color='royalblue' if key=='blue' else 'seagreen')
ax.plot([0,180],[0,180],'--',color='grey',label='Nominal movement')
ax.set(xlabel='Filename increment (degrees)',ylabel='Rotation from first image (degrees)',title='Movement toward decreasing camera-frame angles')
ax.legend();fig.tight_layout();fig.savefig(out/'rotation.png')
write_csv('summary.csv',summary)
