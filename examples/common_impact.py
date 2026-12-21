"""CPU research comparison with the archived OpenCourant test set."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from hidennbench.impact_data import Inputs, check
from hidennbench.shell_patch import derivatives

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs_for_run(a):
    p=a['params']
    code=p['run_id'][:3]
    check(code=='E04','unsupported contact topology')
    radius=p['diameter']/2
    z=radius+(1+p['thickness'])/2+.25
    centre=np.array([p['offset'],0.,z])
    moving=(a['node_part']==2).astype(np.int32)
    np.testing.assert_allclose(np.linalg.norm(a['x'][moving==1]-centre,axis=1),radius,atol=2e-7)
    tools=np.array([[1,*centre,radius,.5,p['friction'],1.]])
    fixed=np.zeros(len(a['x']),dtype=np.int32)
    fixed[a['fixed']]=1
    check(fixed.sum()==300 and not len(a['pairs']),'wrong support')
    body=a['part']==1
    return a['quad'][body].astype(np.int32),a['thick'][body],tools,fixed,moving


def simulate(lib,x,q,t,mat,tools,bc,moving,mass,speed,times,step):
    n=len(x)
    ptr,idx,dN,area=derivatives(x,q)
    pred=np.zeros((len(times),n,3))
    diag=np.zeros((len(times),9))
    ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn=ct.CDLL(str(lib.resolve())).simulate
    fn.argtypes=[ct.c_int]*4+[dp]+[ip]*5+[dp]*6+[ct.c_double]*3+[dp]*2
    fn.restype=ct.c_int
    check(n==len(bc)==len(moving) and q.shape==(len(t),4) and mat.shape==(19,),'input shape')
    check(tools.shape[1]==8 and times[0]==0 and step>0 and mass>0 and speed>0,'controls')
    check((q>=0).all() and (q<n).all() and (t>0).all(),'topology')
    rc=fn(n,len(q),len(times),len(tools),x,q,ptr,idx,bc,moving,dN,area,t,mat,tools,times,
          mass,speed,step,pred,diag)
    check(rc==0 and np.isfinite(pred).all() and np.isfinite(diag).all(),f'integration failed {rc}')
    check(np.max(np.abs(pred[:,bc==1]))<1e-10,'fixed nodes moved')
    return pred,diag


def solve(d,k,lib,folder,step):
    import sys
    sys.path.append(str(d.comparison.resolve()))
    from metrics import history
    folder.mkdir(exist_ok=True,parents=True)
    dst=folder/(k+'.npz')
    a=d.get(k)
    p=a['params']
    src=[Path(__file__),ROOT/'src/hidennbench/shell_patch.py',ROOT/'src/hidennbench/impact_data.py',
         ROOT/'src/hidennbench/solvers/impact_shell.cpp',lib,d.comparison/'metrics.py']
    hashes={f.name:sha(f) for f in src}
    if dst.exists():
        with np.load(dst) as z:
            prev=json.loads(str(z['record']))
        check(prev['hashes']==hashes and prev['step']==step and prev['deck']==a['deck'],'existing calculation')
        return
    print('start',k,step,flush=True)
    start=time.perf_counter()
    cpu=time.process_time()
    q,t,tools,bc,moving=inputs_for_run(a)
    pred,diag=simulate(lib,a['x'],q,t,a['material'],tools,bc,moving,p['mass'],p['velocity'],a['time'],step)
    elapsed=time.perf_counter()-start
    cost=time.process_time()-cpu
    true=d.group(k)['fields/displacement'][:]
    np.testing.assert_allclose(true[0],0,atol=1e-9)
    result=history(a['time'],true,pred,'direct')
    result['mode']='C-HiDeNN physical time integration'
    record=dict(id=k,hashes=hashes,deck=a['deck'],index=d.index_sha,step=step,
                wall_s=elapsed,cpu_s=cost,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                nodes=len(a['x']),history=result,max_overlap_mm=diag[-1,6],
                energy_ratio_range=[float(diag[1:,8].min()),float(diag[1:,8].max())],
                steps=int(diag[-1,0]))
    check(result['frames']==len(a['time'])-1,'missing frame')
    with dst.open('xb') as f:
        np.savez_compressed(f,u=pred,diag=diag,time=a['time'],record=json.dumps(record,allow_nan=False))
    print(k,result['rmse_mm'],result['max_nodal_magnitude_mm'],record['max_overlap_mm'],
          record['energy_ratio_range'],elapsed,cost,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('runs',nargs='+')
    ap.add_argument('--comparison',type=Path,default=ROOT.parent/'crashtral/comparison')
    ap.add_argument('--archive',type=Path,default=ROOT/'work/opencourant_test_inputs.zip')
    ap.add_argument('--lib',type=Path,default=ROOT/'work/shell_e04.so')
    ap.add_argument('--out',type=Path,default=ROOT/'work/common_impact')
    ap.add_argument('--step',type=float,default=.0002)
    args=ap.parse_args()
    data=Inputs(args.comparison,args.archive)
    for selected in args.runs:
        ids=[k for k in data.rows if k==selected or k[:3]==selected]
        check(bool(ids),'unknown test ID')
        for run in ids:
            solve(data,run,args.lib,args.out,args.step)
