"""Build refined.xml from calibrated.xml and the two original finger STLs."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Finger-local distance from fingertip along -Y. First cut near the end of
# the flat contact face, second at the transition to the widening shank.
CUTS = (0.010, 0.045)


def numbers(values):
    return ' '.join(f'{v:.9g}' for v in np.ravel(values))


def triangles(path):
    """Read the binary STL triangle records (metres, little endian)."""
    record = np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    with path.open('rb') as f:
        f.seek(80)
        count = int.from_bytes(f.read(4), 'little')
        faces = np.fromfile(f, dtype=record)
    if len(faces) != count or not count or not np.isfinite(faces['v']).all():
        raise ValueError(f'Invalid binary STL: {path}')
    return faces['v'].astype(float)


def sections(faces):
    """Slice triangles, including edge intersections on both sides of each cut.

    MuJoCo constructs one convex hull per point cloud. All coordinates stay
    in the link frame. Splitting avoids a single convex bridge over the taper.
    """
    a = faces.reshape(-1, 3)
    b = np.roll(faces, 1, axis=1).reshape(-1, 3)
    da, db = -a[:, 1], -b[:, 1]
    bounds = (da.min(), *CUTS, da.max())
    for lo, hi in zip(bounds, bounds[1:]):
        parts = [a[(da >= lo) & (da <= hi)]]
        for cut in (lo, hi):
            mask = (da - cut) * (db - cut) < 0
            t = (cut - da[mask]) / (db[mask] - da[mask])
            parts.append(a[mask] + (b[mask] - a[mask]) * t[:, None])
        yield np.unique(np.round(np.vstack(parts), 9), axis=0)


def fingers(tree):
    asset = tree.find('asset')
    for link in ('link7', 'link8'):
        path = asset.find(f"mesh[@name='{link}']").get('file')
        segments = []
        for i, points in enumerate(sections(triangles(ROOT / 'meshes' / path))):
            name = f'{link}_hull_{i}'
            ET.SubElement(asset, 'mesh', name=name, vertex=numbers(points))
            segments.append(name)
        for side in ('left', 'right'):
            label = f'{side}_{link}'
            body = tree.find(f".//body[@name='{label}']")
            old = body.find(f"geom[@name='{label}_pad']")
            contacts = {k: v for k, v in old.attrib.items()
                        if k not in ('pos', 'size', 'name', 'type')}
            for box in body.findall("geom[@type='box']"):
                body.remove(box)
            # Preserve the URDF visual and explicit link inertia. Keep the
            # existing *_pad suffix for both replay and policy contact logs.
            for i, mesh in enumerate(segments):
                ET.SubElement(body, 'geom', type='mesh', mesh=mesh, mass='0',
                              name=f'{label}_{i}_pad', **contacts)


def dish(tree):
    """Tile a 96-sided floor with a central box and four circular segments.

    A box gives stable multi-point resting contacts with the cube. The four
    segments end exactly at the box faces, with no overlapping support layers.
    """
    plate = tree.find(".//body[@name='plate']")
    base = plate.find("geom[@type='cylinder']")
    radius, depth = map(float, base.get('size').split())
    box = plate.find("geom[@rgba='0 0 0 0']")
    half = radius / np.sqrt(2)
    box.attrib.update(size=numbers([half, half, depth]), name='plate_floor')
    theta = np.linspace(-np.pi / 4, np.pi / 4, 25)
    points = [[radius * np.cos(t), radius * np.sin(t), z]
              for z in (-depth, depth) for t in theta]
    ET.SubElement(tree.find('asset'), 'mesh', name='plate_arc', vertex=numbers(points))
    shared = {k: v for k, v in box.attrib.items() if k not in ('type', 'size', 'name')}
    for i in range(4):
        ET.SubElement(plate, 'geom', type='mesh', mesh='plate_arc',
                      name=f'plate_arc_{i}', euler=numbers([0, 0, i * np.pi / 2]), **shared)


def build():
    tree = ET.parse(ROOT / 'calibrated.xml')
    tree.getroot().set('model', 'PiPER | STL contacts')
    fingers(tree)
    dish(tree)
    ET.indent(tree)
    return ET.tostring(tree.getroot(), encoding='unicode')


if __name__ == '__main__':
    (ROOT / 'refined.xml').write_text(build(), encoding='utf-8')
