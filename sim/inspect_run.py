"""Replay saved simulator poses without an accelerator, model or robot."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from camera_test import Calibrated
from sim import ROOT, mj

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chunk', type=int, choices=(10,25), default=25)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    run = ROOT.parent / 'examples' / f'episode0_c{args.chunk}'
    with np.load(run / 'trace.npz', allow_pickle=False) as f:
        poses = f['qpos']
        contacts = f['contact']
    env = Calibrated()
    try:
        assert poses.shape == (1200, env.m.nq) and np.isfinite(poses).all()
        plate = env.d.body('plate').xpos[:2]
        distance = np.linalg.norm(poses[-1, :2] - plate)
        print(f'Plate XY distance {distance * 1000:.2f} mm, shared contact {contacts.all(1).sum()} frames')
        if args.chunk == 25:
            assert contacts.all(1).sum() == 51 and distance < .01
            assert .075 < poses[-1,2] < .081 and not contacts[-1].any()
        else:
            assert not contacts[:,0].any() and distance > .045
        if args.render:
            frames = []
            for i in (0,306,423,510,900,1199):
                env.d.qpos[:] = poses[i]
                mj.mj_forward(env.m, env.d)
                frames.append(env.frame('cam_high'))
            montage = np.vstack([np.hstack(frames[:3]),np.hstack(frames[3:])])
            Image.fromarray(montage).save(f'run_{args.chunk}.png')
    finally:
        env.close()

if __name__ == '__main__':
    main()
