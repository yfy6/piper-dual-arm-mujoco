from sim import *
class Calibrated(Scene):
    def __init__(self):
        self.m=mj.MjModel.from_xml_path(str(ROOT/'calibrated.xml'))
        self.d=mj.MjData(self.m)
        self.renderer=None
        self.reset()
if __name__=='__main__':
    e=Calibrated()
    q=np.load(ROOT/'episode0.npz')['q']
    before=e.d.cam_xpos.copy()
    for i in [0,160,235,308,503,680]:
        e.set_pose(q[i])
        for c in CAMS:
            Image.fromarray(e.frame(c)).save(ROOT/f'fit_{c}_{i}.jpg',quality=96)
    after=e.d.cam_xpos.copy()
    for c in CAMS:
        j=e.m.camera(c).id
        shift=np.linalg.norm(after[j]-before[j])
        print(c,'mount',e.m.body(e.m.cam_bodyid[j]).name,'shift',shift)
        assert shift==0 if c=='cam_high' else shift>.01
    e.reset()
    for a in np.load(ROOT/'episode0.npz')['action']: e.step(a)
    print('replay final',e.d.qpos[:3])
    assert np.linalg.norm(e.d.qpos[:3]-[-.354138,.518201,.077965])<.001
    e.close()
