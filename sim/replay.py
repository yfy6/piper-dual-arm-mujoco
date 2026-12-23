"""Replay recorded absolute targets. All objects move via contacts alone."""
from sim import *
import argparse,subprocess,json
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',action='store_true')
    parser.add_argument('--scene', choices=('scene', 'calibrated', 'refined'), default='scene')
    args=parser.parse_args()
    e=Scene(args.scene)
    data=np.load(ROOT/'episode0.npz')['action']
    movie=None
    if args.video:
        movie=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','30','-i','pipe:0','-c:v','libx264','-threads','3','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'replay.mp4')],stdin=subprocess.PIPE)
    log=[]
    try:
        if args.video: r=mj.Renderer(e.m,720,1280)
        for i,a in enumerate(data):
            e.step(a)
            sides=set()
            for c in e.d.contact:
                pair=[e.m.geom(g).name for g in c.geom]
                if 'cube_surface' in pair:
                    sides.update(n.split('_')[0] for n in pair if n.endswith('_pad'))
            log.append(dict(frame=i,xyz=e.d.qpos[:3].tolist(),contact=sorted(sides)))
            if i in (0,308,390,503,560,680,907):
                print(log[-1],flush=True)
                if args.video:
                    for cam in CAMS:
                        Image.fromarray(e.frame(cam)).save(ROOT/f'{cam}_{i}.jpg',quality=96)
            if args.video and i%3==0:
                r.update_scene(e.d,camera='overview')
                frame=r.render()
                movie.stdin.write(frame.tobytes())
                if i in (0,390,504,570,906):
                    Image.fromarray(frame).save(ROOT/f'view_{i}.jpg',quality=96)
        for _ in range(30): e.step(data[-1])
        dist=np.linalg.norm(e.d.qpos[:2]-e.d.body('plate').xpos[:2])
        report=dict(scene=args.scene,steps=len(data),peak_center_z=max(t['xyz'][2] for t in log),plate_error_m=float(dist),final_center=e.d.qpos[:3].tolist(),purple_center=e.d.qpos[7:10].tolist())
        print(report)
        assert log[390]['contact']==['right'] and log[503]['contact']==['left','right'] and log[560]['contact']==['left']
        assert dist<.045 and .075<e.d.qpos[2]<.081 and np.linalg.norm(e.d.qvel[:3])<.005
        (ROOT/'report.json').write_text(json.dumps(report,indent=2))
    finally:
        if movie:
            movie.stdin.close()
            if movie.wait(): raise RuntimeError('ffmpeg failed')
            r.close()
        e.close()
if __name__=='__main__': main()
