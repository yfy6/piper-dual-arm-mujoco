"""Apply calibrated cameras to the original XML without overwriting the replay baseline."""
import json,xml.etree.ElementTree as E
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
tree=E.parse(root/'scene.xml')
cams=json.loads((root/'cameras.json').read_text())
def s(p): return ' '.join('%.9g'%x for x in p)
for key,t in cams.items():
    camera=tree.find(f".//camera[@name='{key}']")
    origin=np.array(t['pos'])
    x,y=np.reshape(t['xyaxes'],(2,3))
    normal=np.cross(x,y)
    camera.attrib.update(pos=s(origin),xyaxes=s(t['xyaxes']),fovy=str(t['fovy']))
    if key=='cam_high':
        # Render housing only, mounted on world, outside the image plane.
        w=tree.find('worldbody')
        E.SubElement(w,'geom',name='fixed_camera',type='box',pos=s(origin+.017*normal),size='.062 .014 .014',material='frame',xyaxes=s(t['xyaxes']),contype='0',conaffinity='0',mass='0')
    else:
        side=key.split('_')[1]
        b=tree.find(f".//body[@name='{side}_gripper_base']")
        assert b.find('camera') is camera
        bracket,case,face,*lenses=[el for el in b.findall('geom') if el.get('mass')=='0']
        for el,off,dx in zip([case,face,*lenses],[.016,.004,.002,.002,.002],[0,0,-.027,.019,.028]):
            el.set('xyaxes',s(t['xyaxes']))
            el.set('pos',s(origin+normal*off+x*dx))
        case.set('size','.039 .012 .011')
        face.set('size','.036 .010 .001')
        bracket.attrib.update(type='capsule',size='.008',fromto=s([-.032,0,.027,*list(origin+.02*normal)]))
        del bracket.attrib['pos']
E.indent(tree)
tree.write(root/'calibrated.xml',encoding='unicode')
