"""Multi-part extension of the held-out C-HiDeNN impact evaluation."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from common_impact import ROOT, Inputs, check, derivatives, sha


from hidennbench.common_assembly import geometry, compute


def evaluate(data,k,lib,folder,step):
    sys.path.append(str(data.comparison.resolve()))
    from metrics import history
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(k+'.npz')
    a=data.get(k)
    sources=[Path(__file__),ROOT/'src/hidennbench/shell_patch.py',ROOT/'src/hidennbench/impact_data.py',
             ROOT/'src/hidennbench/solvers/impact_shell.cpp',ROOT/'src/hidennbench/solvers/impact_assembly.cpp',
             lib,data.comparison/'metrics.py']
    hashes={f.name:sha(f) for f in sources}
    if hashes[lib.name]=='e48090ad2156c2d9b4194cbc832c9152567c42c08118361056e0cac6dcd8178d':
        # Keep the same penalty-contact build for every E09 case.
        hashes['impact_assembly.cpp']=sha(ROOT/'work/impact_assembly_5ba98e0.cpp')
        check(hashes['impact_assembly.cpp']=='5ba98e078a6e916eaa7dbf3b7ce1f792373b6aa34d91b7d55bcb91eb349b85e4','archived version')
    if dest.exists():
        with np.load(dest) as z:
            prev=json.loads(str(z['record']))
        check(prev['deck']==a['deck'] and prev['index']==data.index_sha,'existing input changed')
        return
    print('start',k,step,flush=True)
    start,cpu=time.perf_counter(),time.process_time()
    pred,diag=compute(a,lib,step)
    elapsed,cost=time.perf_counter()-start,time.process_time()-cpu
    true=data.group(k)['fields/displacement'][:]
    result=history(a['time'],true,pred,'direct')
    result['mode']='C-HiDeNN physical time integration'
    record=dict(id=k,hashes=hashes,deck=a['deck'],index=data.index_sha,step=step,
                wall_s=elapsed,cpu_s=cost,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                nodes=len(a['x']),history=result,max_overlap_mm=diag[-1,6],max_self_overlap_fraction=diag[-1,9],
                energy_ratio_range=[float(diag[1:,8].min()),float(diag[1:,8].max())],
                steps=int(diag[-1,0]))
    check(result['frames']==len(a['time'])-1,'missing frame')
    with dest.open('xb') as f:
        np.savez_compressed(f,u=pred,diag=diag,time=a['time'],record=json.dumps(record,allow_nan=False))
    print(k,result['rmse_mm'],result['max_nodal_magnitude_mm'],record['max_overlap_mm'],
          record['max_self_overlap_fraction'],record['energy_ratio_range'],elapsed,cost,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('runs',nargs='+')
    ap.add_argument('--comparison',type=Path,default=ROOT.parent/'crashtral/comparison')
    ap.add_argument('--archive',type=Path,default=ROOT/'work/opencourant_test_inputs.zip')
    ap.add_argument('--lib',type=Path,default=ROOT/'work/assembly.so')
    ap.add_argument('--out',type=Path,default=ROOT/'work/common_impact')
    ap.add_argument('--step',type=float,default=.0002)
    args=ap.parse_args()
    d=Inputs(args.comparison,args.archive)
    for selected in args.runs:
        ids=[k for k in d.rows if k==selected or k[:3]==selected]
        check(bool(ids),'unknown test ID')
        for run in ids:
            evaluate(d,run,args.lib,args.out,args.step)
