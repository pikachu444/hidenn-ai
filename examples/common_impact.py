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


from hidennbench.common_impact import inputs_for_run, simulate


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
