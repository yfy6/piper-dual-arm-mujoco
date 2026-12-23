"""Recompute motion metrics from the archived runs without loading MuJoCo."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def metrics(folder):
    config = json.loads((folder / 'config.json').read_text())
    with np.load(folder / 'trace.npz', allow_pickle=False) as trace:
        # Two free objects, then per arm six hinges and two finger slides.
        angles = trace['qpos'][:, 14:].reshape(-1, 2, 8)[:, :, :6].astype(float)
        np.testing.assert_allclose(angles[:-1], trace['state'][1:].reshape(-1, 2, 7)[:, :, :6],
                                   rtol=0, atol=1e-6)
        contact = trace['contact']
        assert len(angles) == config['steps'] == len(contact)
        assert np.isfinite(angles).all()
        fps = config['fps']
        # Unfiltered finite differences, one RMS over all times and 12 hinges.
        def rms(order):
            dx = np.diff(angles, n=order, axis=0) * fps**order
            return float(np.sqrt(np.mean(dx**2)))
        return dict(chunk=config['chunk'], calls=len(trace['plans']),
                    shared_steps=int(contact.all(1).sum()),
                    acceleration_rms=rms(2), jerk_rms=rms(3))


if __name__ == '__main__':
    runs = [metrics(ROOT / 'examples' / f'episode0_c{k}') for k in (10, 25)]
    print(json.dumps(runs, indent=2))
    print(f"Jerk RMS change: {100*(runs[1]['jerk_rms']/runs[0]['jerk_rms']-1):.2f}%")
