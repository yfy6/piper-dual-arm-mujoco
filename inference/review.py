"""Inspect saved closed loop transitions. Run on Windows or Linux."""
import numpy as np
from pathlib import Path
import sys
root=Path(sys.argv[1])
r=np.load(root/'trace.npz')
p=r['qpos']
a=r['targets']
print('executed',len(p),'model calls',len(r['plans']),'median ms',np.median(r['seconds'][1:])*1000)
for k,x in enumerate(['left','right']):
    steps=np.flatnonzero(r['contact'][:,k])
    print(x,'finger contact ranges',[(int(t[0]),int(t[-1])) for t in np.split(steps,np.where(np.diff(steps)>1)[0]+1) if len(t)])
print('peak',np.argmax(p[:,2]),p[:,2].max(),'end',p[-1,:3])
print('max change in angle target',np.abs(np.diff(a,axis=0)).max(0).round(3))
print('min/max grip',np.array([a[:,[6,13]].min(0),a[:,[6,13]].max(0)]))
print('last 1 s cube movement',np.ptp(p[-30:,:3],axis=0))
