"""C-HiDeNN shell interface. Inputs and compiled library are supplied by the caller."""

import ctypes as ct
import numpy as np
from hidennbench.shell_patch import derivatives
from hidennbench.impact_data import check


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
        # A failure on the first cycle writes a zero cycle counter.
        frame = -100 - rc
        if 0 < frame < len(diag):
            raise ArithmeticError(f'integration failed {rc}, failed frame diagnostics {diag[frame]}')
        raise ArithmeticError(f'integration failed {rc}')
    check(not np.any(pred[:,bc==1]),'fixed nodes moved')
    if len(links):
        span=x[links[:,0]]-x[links[:,1]]
        lengths=np.linalg.norm(span+pred[:,links[:,0]]-pred[:,links[:,1]],axis=2)
        np.testing.assert_allclose(lengths,np.broadcast_to(np.linalg.norm(span,axis=1),lengths.shape),atol=1e-8)
    return pred,diag
