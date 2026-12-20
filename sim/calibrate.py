"""Manual landmarks, episode 0, RGB 640x480. Fit only camera transforms, never change physics."""
import numpy as np, json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as X
from pathlib import Path
from math import pi
root=Path(__file__).resolve().parent
q=np.load(root/'episode0.npz')['q']
joints=X.parse(root/'piper_description.urdf').findall('joint')[1:7]
def fk(i,k):
    rot=R.from_euler('z',pi/2+(-.044 if k==0 else .05))
    pos=np.array([-.299 if k==0 else .299,0.,0.])
    for j,x in zip(joints,q[i,k:k+6]):
        g=lambda key:np.fromstring(j.find('origin').get(key),sep=' ')
        pos+=rot.apply(g('xyz'))
        rot=rot*R.from_euler('xyz',g('rpy'))*R.from_euler('z',x)
    return pos,rot
plate=[-.332,.505,.0635]
purple=[.282,.388,.107]
cube=[.371,.39,.074]
out={}
def axes(xy):
    a,b=np.array(xy).reshape(2,3)
    a/=np.linalg.norm(a)
    z=np.cross(a,b);z/=np.linalg.norm(z)
    return R.from_matrix(np.array([a,np.cross(z,a),z]).T)
def fit(name,pos,xy,fovy,points,hold):
    base=axes(xy)
    p=np.array([p for p,u in points])
    target=np.array([u for p,u in points])
    test=np.isin(np.arange(len(p)),hold)
    def unpack(d):
        return np.array(pos)+d[:3],base*R.from_rotvec(d[3:6]),240/np.tan(np.deg2rad(fovy/2))+d[6]
    def errors(d):
        c,r,f=unpack(d)
        local=r.inv().apply(p-c)
        return local[:,:2]*[-f,f]/local[:,2:]+[320,240]-target
    scales=[.03,.04,.05,.05,.05,.05,23] if name=='cam_high' else [.009,.006,.009,.065,.07,.045,43]
    d=least_squares(lambda x:np.r_[errors(x)[~test].ravel()/7,x/scales],np.zeros(7),loss='soft_l1').x
    c,r,f=unpack(d)
    score=lambda x:np.linalg.norm(errors(x),axis=1)
    print(name,'prior -> fit (px)',np.round(np.c_[score(np.zeros(7)),score(d),test],1).T)
    out[name]=dict(pos=c.tolist(),xyaxes=r.as_matrix().T[:2].flatten().tolist(),fovy=float(np.rad2deg(2*np.arctan(240/f))),fit_px=float(score(d)[~test].mean()),held_px=float(score(d)[test].mean()),prior_held_px=float(score(np.zeros(7))[test].mean()),landmarks=len(p),held=len(hold))
a=[(0,0,.1358,103,280),(0,7,.1358,476,283),(0,0,.053,86,339),(0,7,.053,487,338),(503,0,.052,210,183),(503,7,.052,315,157),(308,7,.131,472,222),(680,0,.132,144,171),(160,7,.1358,489,248),(390,7,.1358,389,117),(560,0,.1358,219,136),(454,7,.1358,275,146)]
pts=[]
for i,k,z,u,v in a:
    p,r=fk(i,k);pts.append((p+r.apply([0,0,z]),[u,v]))
pts.extend([(plate,[149,177]),(purple,[433,218]),(cube,[471,224])])
fit('cam_high',[.017,.004,.806],[.999,-.003,.044,-.0175,.909,.417],61.93,pts,[8,9,10,11])
def wrist(k,samples,extra,hold,tips):
    pts=[]
    for i,obj,x,y in samples+extra:
        p,r=fk(i,k)
        pts.append((r.inv().apply(obj-p),[x,y]))
    for i,u1,u2,v in tips:
        g=np.clip(q[i,k+6],0,.07)
        for sign,u in [(1,u1),(-1,u2)]:
            pts.append(([-.011,sign*g/2,.1358],[u,v]))
    if k==0: fit('cam_left_wrist',[-.069,0,.047],[0,-1,0,-.911,0,.412],56,pts,hold)
    else: fit('cam_right_wrist',[-.076,-.004,.047],[0,-1,0,-.87,0,.493],53,pts,hold)
wrist(0,[(0,plate,225,370),(100,plate,211,391),(160,plate,178,314),(200,plate,177,180),(235,plate,157,179),(270,plate,165,246),(308,plate,166,249),(800,plate,243,240),(907,plate,253,392)],[(390,purple,550,220),(454,purple,517,195),(503,purple,507,192)],[2,5,7,10],[(0,320,320,306),(235,270,367,306),(454,179,461,306),(745,219,422,306)])
wrist(7,[(0,cube,494,321),(100,cube,516,318),(160,cube,534,393),(235,[.371,.39,.101],353,285)],[(0,purple,332,288),(100,purple,353,294),(200,purple,169,369),(640,purple,390,381),(680,purple,387,385),(745,purple,372,276),(800,purple,401,181)],[1,5,8,10],[(0,321,323,305),(270,186,461,304),(560,198,453,304)])
print(out)
(root/'cameras.json').write_text(json.dumps(out,indent=2))
