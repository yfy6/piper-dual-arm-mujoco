"""Closed loop on MuJoCo only. No robot or demonstration action input."""
import os,argparse,time,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from sim import CAMS, PROMPT, Scene
import jax
from piper_config import PIPER
from openpi.policies import policy_config
parser=argparse.ArgumentParser()
parser.add_argument('--chunk',type=int,default=25,choices=range(1,51))
parser.add_argument('--steps',type=int,default=1200)
parser.add_argument('--run',default=None)
parser.add_argument('--seed',type=int,default=0)
parser.add_argument('--scene', choices=('calibrated', 'refined'), default='calibrated')
args=parser.parse_args()
if args.run is None:
    args.run=f"c{args.chunk}_{time.strftime('%Y%m%d_%H%M%S')}"
assert 0<args.steps<=3000 and Path(args.run).name==args.run and args.run not in ('.','..')
print('Device',jax.devices(),flush=True)
assert len(jax.devices())==1 and jax.devices()[0].platform=='gpu'
c=PIPER
assert c.data.default_prompt==PROMPT
print('Loading 9999',PROMPT,flush=True)
model=policy_config.create_trained_policy(c,Path(os.getenv('CHECKPOINT','9999')).resolve(),sample_kwargs={'num_steps':10})
model._rng=jax.random.key(args.seed)
env=Scene(args.scene)
out=Path('runs')/args.run
out.mkdir(parents=True,exist_ok=False)
(out/'config.json').write_text(json.dumps(dict(**vars(args),prompt=PROMPT,checkpoint='9999',fps=30),indent=2))
traj=[]; pred=[]; timings=[]; touch=[]; state=[]; actions=[]
video=None
try:
    print('Calibrated cameras ready. Beginning closed loop.',flush=True)
    for i in range(0,args.steps,args.chunk):
        obs=env.observation()
        frame=np.stack([obs['images'][k].transpose(1,2,0) for k in CAMS])
        t=time.perf_counter()
        plan=model.infer(obs)['actions']
        timings.append(time.perf_counter()-t)
        assert plan.shape==(50,14) and np.isfinite(plan).all()
        if video is None:
            video=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x480','-r',str(30/args.chunk),'-i','pipe:0','-c:v','libx264','-threads','3','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'policy.mp4')],stdin=subprocess.PIPE)
        wrists=np.vstack([np.asarray(Image.fromarray(g).resize((320,240))) for g in frame[1:]])
        mosaic=np.hstack((frame[0],wrists))
        video.stdin.write(mosaic.tobytes())
        if i%100==0 or i==0: Image.fromarray(mosaic).save(out/f'{i:04}.jpg',quality=94)
        pred.append(plan.copy())
        for a in plan[:min(args.chunk,args.steps-i)]:
            state.append(env.state())
            actions.append(a.copy())
            env.step(a)
            assert np.isfinite(env.d.qpos).all()
            traj.append(env.d.qpos.copy())
            sides=set()
            for contact in env.d.contact:
                names=[env.m.geom(g).name for g in contact.geom]
                if 'cube_surface' in names: sides.update(n.split('_')[0] for n in names if n.endswith('_pad'))
            touch.append(['left' in sides,'right' in sides])
        if i%50==0 or i==0:
            print(i,'infer_s',round(timings[-1],3),'cube',traj[-1][:3].round(3),'grip',env.state()[[6,13]].round(3),'tips',[env.d.site(k+'_tcp').xpos.round(3).tolist() for k in ('left','right')],flush=True)
        if abs(traj[-1][0])>1.0 or traj[-1][2]<-.05: break
    path=np.array(traj); mask=np.array(touch);err=np.linalg.norm(path[-1,:2]-env.d.body('plate').xpos[:2])
    np.savez_compressed(out/'trace.npz',state=state,targets=actions,plans=pred,qpos=path,contact=mask,seconds=timings)
    peak=path[:,2].max()
    end=bool(err<.045 and .075<path[-1,2]<.081 and not mask[-1].any())
    result=dict(steps=len(path),peak_cube_z=float(peak),lift_m=float(peak-.074),final_xyz=path[-1,:3].tolist(),plate_distance_m=float(err),left_contact_frames=int(mask[:,0].sum()),right_contact_frames=int(mask[:,1].sum()),both_frames=int(mask.all(1).sum()),placed=end,median_policy_s=float(np.median(timings[1:] or timings)))
    print(result,flush=True)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    Image.fromarray(env.frame('cam_high')).save(out/'final.png')
finally:
    if video:
        video.stdin.close()
        if video.wait(): raise RuntimeError('ffmpeg failed')
    env.close()
