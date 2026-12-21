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


def geometry(a):
    p=a['params']
    code=p['run_id'][:3]
    rigid=[part['id'] for part in a['parts'] if part['rigid']]
    check(code!='E04' and 2 in rigid,'wrong study')
    x=a['x']
    moving=(a['node_part']==2).astype(np.int32)
    fixed=np.zeros(len(x),dtype=np.int32)
    fixed[a['fixed']]=1
    body=~np.isin(a['part'],rigid)
    q=a['quad'][body].astype(np.int32)
    t=a['thick'][body].astype(float)
    check(not np.any(moving[q]),'rigid mesh in elastic body')
    links=a['pairs'].astype(np.int32)
    check(not np.any(fixed[links]) and np.unique(links).size==links.size and np.isin(links,q).all(),'weld layout')
    mu=p.get('wall_friction',p['friction'])
    tools=[]
    plate=np.zeros(13)
    for pid in rigid:
        nodes=x[a['node_part']==pid]
        centre=(nodes.max(0)+nodes.min(0))*.5
        rel=nodes-centre
        thickness=np.unique(a['thick'][a['part']==pid])
        check(len(thickness)==1,'tool thickness')
        half=thickness[0]/2
        if code in ('E03','E08','E09'):
            cylinder=code!='E09'
            radius=np.linalg.norm(rel[:,[0,2]] if cylinder else rel,axis=1)
            np.testing.assert_allclose(radius,radius.mean(),atol=1e-5)
            tools.append([2 if cylinder else 1,*centre,radius.mean(),half,mu,float(pid==2)])
        else:
            angle=np.deg2rad(p.get('angle',0))
            axis=np.array([np.cos(angle),0,np.sin(angle)])
            normal=np.array([np.sin(angle),0,-np.cos(angle)])
            np.testing.assert_allclose(rel@normal,0,atol=1e-5)
            plate=np.r_[centre,axis,normal,np.max(rel@axis),np.max(rel[:,1]),half,mu]
    return q,t,np.array(tools,dtype=float).reshape(-1,8),plate,fixed,moving,links


def compute(a,lib,step):
    q,t,tools,plate,bc,moving,links=geometry(a)
    x=a['x']
    p=a['params']
    times=a['time']
    n=len(x)
    ptr,idx,dN,area=derivatives(x,q)
    pred=np.zeros((len(times),n,3))
    diag=np.zeros((len(times),10))
    ip=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    dp=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn=ct.CDLL(str(lib.resolve())).assembly
    fn.argtypes=[ct.c_int]*5+[dp]+[ip]*6+[dp]*7+[ct.c_double]*4+[dp]*2
    fn.restype=ct.c_int
    check(0<step<=.00025 and a['material'].shape==(19,) and a['x'].shape==(n,3),'controls')
    check(np.all(t>0) and p['mass']>0 and p['velocity']>0 and q.shape==(len(t),4),'body')
    check(q.min()>=0 and q.max()<n and n==len(moving) and links.shape==(len(links),2),'topology')
    rc=fn(n,len(q),len(times),len(tools),len(links),x,q,ptr,idx,bc,moving,links,dN,area,
          t,a['material'],tools,plate,times,p['mass'],p['velocity'],step,p['friction'],pred,diag)
    if rc or not np.isfinite(pred).all() or not np.isfinite(diag).all():
        raise ArithmeticError(f'integration failed {rc}, last complete diagnostics {diag[np.count_nonzero(diag[:,0])]}')
    check(not np.any(pred[:,bc==1]),'fixed nodes moved')
    if len(links):
        span=x[links[:,0]]-x[links[:,1]]
        lengths=np.linalg.norm(span+pred[:,links[:,0]]-pred[:,links[:,1]],axis=2)
        np.testing.assert_allclose(lengths,np.broadcast_to(np.linalg.norm(span,axis=1),lengths.shape),atol=1e-8)
    return pred,diag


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
