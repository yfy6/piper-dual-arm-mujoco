"""Geometry regression checks. Requires only the simulation dependencies."""
import itertools
import xml.etree.ElementTree as ET

import numpy as np

from refine import build, triangles
from sim import ROOT, Scene, mj


def vertices(m, geom):
    """Collision vertices in the link frame, undoing MuJoCo mesh centering."""
    if geom.type[0] == mj.mjtGeom.mjGEOM_BOX:
        points = np.array(list(itertools.product((-1, 1), repeat=3))) * geom.size
    else:
        assert geom.type[0] == mj.mjtGeom.mjGEOM_MESH
        index = geom.dataid[0]
        start = m.mesh_vertadr[index]
        points = m.mesh_vert[start:start + m.mesh_vertnum[index]]
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, geom.quat)
    return points @ rot.reshape(3, 3).T + geom.pos


def collision(m, label):
    body = m.body(label)
    return [vertices(m, m.geom(i)) for i in range(body.geomadr[0], body.geomadr[0]+body.geomnum[0])
            if m.geom_contype[i] or m.geom_conaffinity[i]]


def bounds(v):
    return np.array([v.min(0), v.max(0)])


def check_geometry(old, new):
    for link in ('link7', 'link8'):
        stl = triangles(ROOT / 'meshes' / (link + '.STL')).reshape(-1, 3)
        for side in ('left', 'right'):
            label = side + '_' + link
            shapes = collision(new, label)
            assert len(shapes) == 3
            before = np.vstack(collision(old, label))
            after = np.vstack(shapes)
            errors = [np.max(abs(bounds(v) - bounds(stl))) * 1000 for v in (before, after)]
            print(f'{label}: max bounding-plane deviation from STL {errors[0]:.3f} -> {errors[1]:.5f} mm')
            assert errors[1] < 0.001
    # Check the compiled floor, including between the sampled arc vertices.
    floor = np.vstack([vertices(new, new.geom(n)) for n in
                       ['plate_floor'] + [f'plate_arc_{i}' for i in range(4)]])
    phi = np.linspace(0, 2*np.pi, 96 * 16, endpoint=False)
    radii = np.max(floor[:, :2] @ np.array([np.cos(phi), np.sin(phi)]), axis=0)
    error = np.max(np.abs(radii - .085)) * 1000
    print(f'Plate floor: max support error at 1536 angles {error:.4f} mm')
    assert error < .05 and abs(floor[:, 2].max() - .004) < 1e-7


def rotation(axis, angle):
    """Rodrigues rotation, independent of MuJoCo's Euler conversion."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*cross + (1 - np.cos(angle))*(cross @ cross)


def check_fk(env):
    """Compare all six joint frames and both finger frames per arm to URDF."""
    source = ET.parse(ROOT / 'piper_description.urdf')
    joints = []
    for joint in source.findall('joint'):
        if joint.get('type') == 'fixed':
            continue  # Both fixed transforms in this URDF are identity.
        origin = joint.find('origin')
        xyz = np.fromstring(origin.get('xyz'), sep=' ')
        rpy = np.fromstring(origin.get('rpy'), sep=' ')
        rx, ry, rz = [rotation(a, r) for a, r in zip(np.eye(3), rpy)]
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        joints.append((joint.get('name'), xyz, rz @ ry @ rx, axis))
    assert len(joints) == 8
    worst = 0.
    with np.load(ROOT / 'episode0.npz') as demo:
        sample = demo['q'][::15]
    for q in sample:
        env.set_pose(q)
        for side in ('left_', 'right_'):
            base = env.d.body(side + 'base_link')
            pos, rot = base.xpos.copy(), base.xmat.reshape(3, 3).copy()
            for i, (name, offset, fixed, axis) in enumerate(joints):
                value = env.d.joint(side + name).qpos[0]
                point, frame = pos + rot @ offset, rot @ fixed
                if i < 6:
                    frame = frame @ rotation(axis, value)
                    pos, rot = point, frame
                else:
                    # Parallel jaws are siblings, each relative to the flange.
                    point += frame @ (axis * value)
                link = env.d.body(side + f'link{i+1}')
                worst = max(worst, np.linalg.norm(link.xpos - point))
                assert np.max(abs(link.xmat - frame.ravel())) < 1e-7
    print(f'URDF vs MuJoCo: {len(sample)} poses, max frame-origin difference {worst*1e3:.6f} mm')
    assert worst < 1e-7


def main():
    assert build() == (ROOT / 'refined.xml').read_text(encoding='utf-8'), 'Run python sim/refine.py'
    old, new = Scene('calibrated'), Scene('refined')
    try:
        check_geometry(old.m, new.m)
        # The fixed plate has no DOF. Its collision proxies change its auto-inertia.
        moving = old.m.body_rootid != old.m.body('plate').id
        for field in ('body_mass', 'body_inertia'):
            np.testing.assert_allclose(getattr(old.m, field)[moving], getattr(new.m, field)[moving])
        for field in ('jnt_range', 'actuator_ctrlrange',
                      'cam_pos', 'cam_quat', 'cam_fovy', 'key_qpos'):
            np.testing.assert_allclose(getattr(old.m, field), getattr(new.m, field), atol=1e-10)
        check_fk(new)
    finally:
        old.close()
        new.close()


if __name__ == '__main__':
    main()
