"""Render the recorded 25-step run from the far side, without running a policy."""
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from sim import ROOT, mj

DOCS = ROOT.parent / 'docs'


def presentation_model():
    # Presentation lighting only. No camera/input changes to the policy scene.
    tree = ET.parse(ROOT / 'calibrated.xml')
    world = tree.find('worldbody')
    for geom in world.findall('geom'):
        if geom.get('material') == 'dark' or geom.get('name') == 'fixed_camera':
            world.remove(geom)
    asset = tree.find('asset')
    ET.SubElement(asset, 'texture', type='skybox', builtin='gradient',
                  rgb1='.05 .09 .15', rgb2='.065 .10 .16', width='256', height='1536')
    for name, color in {
        'frame': '.26 .31 .39', 'cloth': '.29 .58 .52',
        'blue': '.035 .48 1', 'ceramic': '.74 .77 .78',
    }.items():
        asset.find(f"material[@name='{name}']").set('rgba', color + ' 1')
    world.find('light').attrib.update(type='directional', dir='0 0 -1', pos='0 .4 1.7')
    tree.find('visual/map').attrib.update(znear='.015', shadowclip='1.2', shadowscale='1')
    # The front view keeps the cube visible between the tips during transfer.
    angle = np.deg2rad(31)
    z = np.array([0., np.cos(angle), np.sin(angle)])
    x = np.array([-1., 0., 0.])
    camera = world.find("camera[@name='overview']")
    camera.attrib.update(
        pos=' '.join(map(str, [0., .295, .235] + 3.2 * z)),
        xyaxes=' '.join(map(str, np.r_[x, np.cross(z, x)])),
        fovy=str(np.rad2deg(2 * np.arctan(1.45 / 6.4 * 9 / 16))),
    )
    tree.find('compiler').set('meshdir', str(ROOT / 'meshes'))
    asset.find("texture[@name='weave']").set('file', str(ROOT / 'cloth.png'))
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))


def main():
    model = presentation_model()
    data = mj.MjData(model)
    with np.load(ROOT.parent / 'examples/episode0_c25/trace.npz') as trace:
        poses = trace['qpos']
    movie = DOCS / 'handover.mp4'
    ffmpeg = ['ffmpeg', '-v', 'error', '-y']
    cmd = ffmpeg + [
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-r', '30',
        '-i', 'pipe:0', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(movie),
    ]
    with mj.Renderer(model, 720, 1280) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for pose in poses[::3]:
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera='overview')
            proc.stdin.write(renderer.render().tobytes())
    if proc.returncode:
        raise RuntimeError('FFmpeg encoding failed')
    # Keep the entire pick, exchange and placement. Omit the idle tail in the loop.
    subprocess.run(ffmpeg + [
        '-i', str(movie), '-t', '10', '-filter_complex',
        'fps=15,scale=864:-2:flags=lanczos,split[a][b];'
        '[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none',
        '-loop', '0', str(DOCS / 'handover.gif'),
    ], check=True)


if __name__ == '__main__':
    main()
