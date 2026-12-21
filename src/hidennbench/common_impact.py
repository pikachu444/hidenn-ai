"""C-HiDeNN shell interface. Inputs and compiled library are supplied by the caller."""

import ctypes as ct
import numpy as np
from hidennbench.shell_patch import derivatives
from hidennbench.impact_data import check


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
