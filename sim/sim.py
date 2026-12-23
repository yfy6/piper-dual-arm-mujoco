"""Headless MuJoCo environment. q = [left joints, width, right joints, width]."""
import os
import sys
import xml.etree.ElementTree as ET
if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
    os.environ.setdefault('MUJOCO_GL','osmesa')
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image
ROOT=Path(__file__).resolve().parent
PROMPT='Pick up the blue cube with the right arm, hand it over to the left arm, and place it on the plate with the left arm.'
CAMS=['cam_high','cam_left_wrist','cam_right_wrist']
def load_model(tree):
    """Resolve assets in Python, including Windows paths outside the ANSI code page."""
    meshdir = tree.find('compiler').get('meshdir', '')
    assets = {}
    for tag in ('mesh', 'texture'):
        for asset in tree.findall(f'asset/{tag}[@file]'):
            name = asset.get('file')
            path = ROOT / (meshdir if tag == 'mesh' else '') / name
            assets[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    xml = ET.tostring(tree.getroot(), encoding='unicode')
    return mj.MjModel.from_xml_string(xml, assets=assets)


class Scene:
    def __init__(self, scene='scene'):
        if scene not in ('scene', 'calibrated', 'refined'):
            raise ValueError(f'Unknown scene: {scene}')
        self.m=load_model(ET.parse(ROOT / f'{scene}.xml'))
        self.d=mj.MjData(self.m)
        self.renderer=None
        self.reset()
    def reset(self):
        mj.mj_resetDataKeyframe(self.m,self.d,0)
        mj.mj_forward(self.m,self.d)
    def state(self):
        a=self.d.qpos[14:].reshape(2,8)
        return np.c_[a[:,:6],a[:,6]-a[:,7]].flatten().astype(np.float32)
    def control(self,q):
        q=np.asarray(q,dtype=float)
        if q.shape!=(14,) or not np.isfinite(q).all(): raise ValueError('Expected 14 finite absolute targets')
        b=q.reshape(2,7)
        u=np.c_[b[:,:6],b[:,6]/2,-b[:,6]/2].ravel()
        return np.clip(u,*self.m.actuator_ctrlrange.T)
    def set_pose(self,q):
        # Kinematic inspection only. Does not move either object.
        self.d.qvel[:]=0
        self.d.qpos[14:]=self.d.ctrl[:]=self.control(q)
        mj.mj_forward(self.m,self.d)
    def step(self,action):
        self.d.ctrl[:]=self.control(action)
        mj.mj_step(self.m,self.d,nstep=20)
        mj.mj_forward(self.m,self.d)
        return self.state()
    def frame(self,cam):
        if self.renderer is None: self.renderer=mj.Renderer(self.m,480,640)
        self.renderer.update_scene(self.d,camera=cam)
        im=self.renderer.render().copy()
        if cam=='cam_high': im[:60]=im[-60:]=0
        return im
    def observation(self):
        # Input to OpenPI policy after dataset repacking, before AlohaInputs.
        return dict(images={c:self.frame(c).transpose(2,0,1).copy() for c in CAMS},state=self.state(),prompt=PROMPT)
    def close(self):
        if self.renderer is not None: self.renderer.close(); self.renderer=None
if __name__=='__main__':
    e=Scene()
    try:
        q0=e.state()
        for i in range(60): e.step(q0)
        print('2s drift',np.max(abs(e.state()-q0)),'objects',e.d.qpos[:3],e.d.qpos[7:10])
        assert np.isfinite(e.d.qpos).all() and np.max(abs(e.state()-q0))<.005
        assert np.max(abs(e.d.qpos[:14]-e.m.key_qpos[0,:14]))<.002
        obs=e.observation()
        for c,v in obs['images'].items():
            assert v.shape==(3,480,640) and v.dtype==np.uint8
            Image.fromarray(v.transpose(1,2,0)).save(ROOT/(c+'.png'))
        with mj.Renderer(e.m,900,1440) as r:
            r.update_scene(e.d,camera='overview')
            Image.fromarray(r.render()).save(ROOT/'overview.png')
        q=np.load(ROOT/'episode0.npz')['q']
        for i in (308,503,680):
            e.reset();e.set_pose(q[i])
            print(i,[e.d.site(side+'_tcp').xpos.round(4).tolist() for side in ('left','right')])
            if i==503: Image.fromarray(e.frame('cam_high')).save(ROOT/'pose503.png')
        e.reset()
        a=e.state();a[[6,13]]=.06
        for i in range(20): e.step(a)
        assert np.max(abs(e.state()[[6,13]]-.06))<.001
        print('Open widths',e.state()[[6,13]])
    finally: e.close()
