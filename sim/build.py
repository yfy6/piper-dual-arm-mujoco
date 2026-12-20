"""Build the dual arm scene from the AgileX link frames (metres, radians)."""
import xml.etree.ElementTree as X
import numpy as np
from math import pi,sin,cos
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
def fmt(a):
    return ' '.join('%.9g'%x for x in a) if isinstance(a,(list,tuple,np.ndarray)) else str(a)
def add(parent,tag,**kw):
    return X.SubElement(parent,tag,{k:fmt(v) for k,v in kw.items()})
r=X.Element('mujoco',model='PiPER | Blue cube handover')
add(r,'compiler',angle='radian',eulerseq='XYZ',meshdir='meshes',balanceinertia='true')
add(r,'option',timestep=.001666666667,integrator='implicitfast',cone='elliptic',impratio=5,iterations=60)
v=add(r,'visual')
add(v,'global',offwidth=1440,offheight=1000)
add(v,'quality',shadowsize=4096,offsamples=4)
add(v,'headlight',ambient=[.43,.43,.45],diffuse=[.32,.32,.32],specular=[.2,.2,.2])
add(v,'map',znear=.002,zfar=8)
asset=add(r,'asset')
w=add(r,'worldbody')
act=add(r,'actuator')
eq=add(r,'equality')
add(w,'light',pos=[-.22,.12,1.7],dir=[.16,.15,-1],cutoff=41,exponent=1,attenuation='1 0 0',diffuse=[.48,.47,.46],specular=[.26,.26,.26])
add(w,'light',pos=[.8,1,1.3],dir=[-.5,-.5,-1],diffuse=[.35,.38,.43],castshadow='false')
for name,color,shine in [('frame','0.125 0.126 0.146',.55),('jaw','0.053 0.058 0.08',.21),('alloy','0.58 0.59 0.62',.5),('cloth','0.305 0.595 0.463',.03),('ceramic','0.78 0.75 0.72',.22),('blue','0.035 0.51 0.755',.09),('violet','0.35 0.245 0.62',.08),('dark','0.112 0.104 0.142',.02)]:
    add(asset,'material',name=name,rgba=color+' 1',specular=shine,shininess=.38)
# Procedural cloth shading, free of baked-in task objects.
from PIL import Image
rng=np.random.default_rng(16)
y,x=np.mgrid[-1:1:768j,-1:1:1024j]
fabric=244+rng.normal(0,3.3,x.shape)
for i in range(36):
    a=rng.uniform(0,pi)
    u,v=x*cos(a)+y*sin(a),y*cos(a)-x*sin(a)
    t=(u-rng.uniform(-1,1)+.016*np.sin(v*6+i))/rng.uniform(.006,.04)
    fabric+=rng.uniform(3,16)*t*np.exp(-t*t-((v-rng.uniform(-1,1))/.33)**2)
Image.fromarray(np.clip(fabric,0,255).astype('uint8')).convert('RGB').save('cloth.png')
add(asset,'texture',name='weave',type='2d',file='cloth.png')
asset.find("material[@name='cloth']").set('texture','weave')
def geom(b,typ,pos,size,mat,**kw):
    return add(b,'geom',type=typ,pos=pos,size=size,material=mat,**kw)
decor=dict(contype=0,conaffinity=0,mass=0)
h=.047
geom(w,'box',[0,.49,h-.018],[.715,.415,.018],'cloth',name='table',friction='0.8 0.005 0.0001')
geom(w,'box',[0,-.008,-.012],[.715,.083,.012],'alloy',name='rail')
geom(w,'box',[0,.923,.4],[1.65,.01,.9],'dark',**decor)
geom(w,'box',[0,0,-.79],[3,3,.025],'dark',**decor)
for x in [-.65,.65]:
    for y in [.1,.83]:
        geom(w,'box',[x,y,-.38],[.025,.025,.38],'frame',**decor)
# Shallow dish with a continuous floor and a segmented, collidable bevel.
plate=add(w,'body',name='plate',pos=[-.332,.505,h])
geom(plate,'cylinder',[0,0,.002],[.085,.002],'ceramic',contype=8,conaffinity=6)
# Box contact proxy for loose objects; fingers still contact the circular dish.
geom(plate,'box',[0,0,.002],[.070,.070,.002],'ceramic',rgba='0 0 0 0',contype=0,conaffinity=1,priority=2,friction='.25 .001 .0001',solref='.008 1')
for i in range(64):
    a=2*pi*i/64
    geom(plate,'box',[.091*cos(a),.091*sin(a),.009],[.012,.00478,.0019],'ceramic',euler=[0,-.66,a])
    geom(plate,'capsule',[.100*cos(a),.100*sin(a),.0165],[.0019,.005],'ceramic',euler=[pi/2,0,a])
for name,typ,pos,sz,mat,mass,angle in [('cube','box',[.371,.39,h+.0271],[.027]*3,'blue',.05,-.46),('purple','cylinder',[.282,.388,h+.0301],[.020,.03],'violet',.047,0)]:
    b=add(w,'body',name=name,pos=pos,euler=[0,0,angle])
    add(b,'freejoint',name=name+'_free')
    geom(b,typ,[0,0,0],sz,mat,name=name+'_surface',mass=mass,condim=4,friction='1.05 0.002 0.0001',solref='.004 1',solimp='.98 .999 .001')
add(w,'camera',name='cam_high',pos=[.017,.004,.806],fovy=61.93)
c=w.find('camera')
c.set('xyaxes','0.999 -0.003 0.044 -0.0175 0.909 0.417')
add(w,'camera',name='overview',pos=[.71,-1.33,1.32],xyaxes='.92 .397 0 -.235 .55 .8',fovy=31)
u=X.parse('piper_description.urdf')
for l in u.findall('link'):
    m=l.find('visual/geometry/mesh')
    if m is not None: add(asset,'mesh',name=l.get('name'),file=m.get('filename').split('/')[-1])
for side,x,yaw,bit,other in [('left',-.299,pi/2-.044,2,5),('right',.299,pi/2+.050,4,3)]:
    for off in [-.052,.052]:
        for dy in [-.052,.052]:
            geom(w,'cylinder',[x+off,dy,.002],[.005,.003],'alloy',**decor)
    geom(w,'box',[x,0,.0001],[.064,.064,.001],'frame',**decor)
    bodies={}
    for j in u.findall('joint'):
        name=j.find('child').get('link')
        pre=side+'_'
        label=pre+name
        origin=j.find('origin')
        if name=='base_link':
            b=add(w,'body',name=label,pos=[x,0,0],euler=[0,0,yaw])
        else:
            b=add(bodies[j.find('parent').get('link')],'body',name=label,pos=origin.get('xyz'),euler=origin.get('rpy'),gravcomp=1)
            inert=u.find(f"link[@name='{name}']/inertial")
            mat=inert.find('inertia')
            add(b,'inertial',pos=inert.find('origin').get('xyz'),mass=inert.find('mass').get('value'),fullinertia=' '.join(mat.get('i'+k) for k in ['xx','yy','zz','xy','xz','yz']))
        bodies[name]=b
        if j.get('type')!='fixed':
            lim=j.find('limit')
            ran=[float(lim.get(k)) for k in ['lower','upper']]
            jid=pre+j.get('name')
            ix=int(j.get('name')[-1])-1
            grip=ix>=6
            add(b,'joint',type='slide' if grip else 'hinge',name=jid,axis=j.find('axis').get('xyz'),range=ran,armature=.008 if grip else .035,damping=1 if grip else .3)
            kp=[520,580,480,165,155,105,2400,2400][ix]
            kv=[32,36,27,6,6,4,12,12][ix]
            f=float(lim.get('effort'))
            add(act,'position',name=jid,joint=jid,kp=kp,kv=kv,ctrlrange=ran,forcerange=[-f,f])
        finger=name in ['link7','link8']
        add(b,'geom',name=label,type='mesh',mesh=name,material='jaw' if finger else 'frame',contype=0 if finger else bit,conaffinity=0 if finger else other,friction='1.6 .002 .0001',condim=4,solref='.005 1')
        if finger:
            geom(b,'box',[0,-.022,.005],[.013,.022,.005],'jaw',name=label+'_pad',rgba='0 0 0 0',contype=bit,conaffinity=other,condim=6,friction='1.45 .004 .0002',solref='.0035 1',solimp='.99 .999 .0005',priority=2)
            geom(b,'box',[0,-.056,.013],[.017,.015,.009],'jaw',rgba='0 0 0 0',contype=bit,conaffinity=other)
        if name=='gripper_base':
            add(b,'site',name=pre+'tcp',pos='0 0 .1358',size=.002,rgba='0 0 0 0')
            geom(b,'box',[-.048,0,.017],[.009,.012,.027],'frame',**decor)
            geom(b,'box',[-.066,0,.033],[.012,.039,.011],'alloy',**decor)
            geom(b,'box',[-.066,0,.0445],[.010,.036,.001],'jaw',**decor)
            for yy in [-.027,.019,.028]:
                geom(b,'cylinder',[-.066,yy,.046],[.0047,.0017],'frame',**decor)
            add(b,'camera',name='cam_'+side+'_wrist',pos=[-.069,0,.047] if side=='left' else [-.076,-.004,.047],xyaxes='0 -1 0 -.911 0 .412' if side=='left' else '0 -1 0 -.87 0 .493',fovy=56 if side=='left' else 53)
    add(eq,'joint',joint1=side+'_joint7',joint2=side+'_joint8',polycoef='0 -1 0 0 0',solref='.006 1')
q=np.load('episode0.npz')['q'][0]
ctrl=[]
for k in [0,7]:
    width=np.clip(q[k+6],0,.07)
    ctrl.extend([*q[k:k+2],min(q[k+2],0),*q[k+3:k+6],width/2,-width/2])
pose=[]
for name in ['cube','purple']:
    b=w.find(f"body[@name='{name}']")
    angle=float(b.get('euler').split()[-1])
    pose.extend([*map(float,b.get('pos').split()),cos(angle/2),0,0,sin(angle/2)])
add(add(r,'keyframe'),'key',name='episode0',qpos=pose+ctrl,ctrl=ctrl)
X.indent(r)
X.ElementTree(r).write('scene.xml',encoding='unicode')
