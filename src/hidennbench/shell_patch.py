"""Surface C-HiDeNN derivatives at quad centres for rotation-free shells."""
from functools import lru_cache
import numpy as np
from .interp.chidenn import _cubic_spline


@lru_cache(maxsize=2048)
def _patch(key):
    """RPI value and its two derivatives at local origin, linear reproduction."""
    y=np.array(key).reshape(-1,2)
    h=np.max(np.linalg.norm(y-y[0],axis=1))
    y=y/h
    rho=2.5
    n=len(y)
    dist=np.linalg.norm(y[:,None]-y[None,:],axis=2)
    P=np.c_[np.ones(n),y]
    K=np.block([[_cubic_spline(dist/rho)[0],P],[P.T,np.zeros((3,3))]])
    r=np.linalg.norm(y,axis=1)
    phi,deriv=_cubic_spline(r/rho)
    grad=-y*(deriv/(rho*np.maximum(r,1e-15)))[:,None]
    w=np.linalg.solve(K,np.vstack([np.c_[phi,grad],np.eye(3)]))[:n]
    w[:,1:]/=h
    return w


def derivatives(x,quads):
    """Blend one-ring patch functions with Q4 weights, keeping folds as creases."""
    X=x[quads]
    J=(X[:,1:3].sum(1)-X[:,[0,3]].sum(1))*.25
    L=(X[:,2:].sum(1)-X[:,:2].sum(1))*.25
    normals=np.cross(J,L)
    area=4*np.linalg.norm(normals,axis=1)
    if (area < 1e-9).any():
        raise ValueError('degenerate shell')
    normals/=area[:,None]*.25
    t=J/np.linalg.norm(J,axis=1)[:,None]
    frame=np.stack([t,np.cross(normals,t)],axis=2)
    centres=X.mean(1)
    jac=np.stack([J,L],axis=1)@frame
    base=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.25
    grad=base @ np.linalg.inv(jac).transpose(0,2,1)
    inc=[[] for _ in x]
    for i,q in enumerate(quads):
        for a in q:
            inc[a].append(i)
    ids=[]
    coeff=[]
    ptr=[0]
    for i,q in enumerate(quads):
        row={}
        for j,a in enumerate(q):
            near=[e for e in inc[a] if abs(normals[e]@normals[i])>.94]
            patch=set(quads[near].ravel())
            patch.remove(a)
            nodes=[a,*sorted(patch)]
            Y=(x[nodes]-centres[i])@frame[i]
            W=_patch(tuple(Y.round(9).ravel()))
            d=W[:,0,None]*grad[i,j]+.25*W[:,1:]
            for node,pair in zip(nodes,d):
                row[node]=row.get(node,0)+pair
        ids.extend(row)
        coeff.extend(row.values())
        ptr.append(len(ids))
    ptr=np.array(ptr,dtype=np.int32)
    ids=np.array(ids,dtype=np.int32)
    coeff=np.array(coeff)
    # Normalize the actual surface Jacobian, so the rest metric is the identity.
    np.testing.assert_allclose(np.add.reduceat(coeff,ptr[:-1]),0,atol=1e-8)
    M=np.add.reduceat(x[ids,:,None]*coeff[:,None,:],ptr[:-1],axis=0)
    factor=np.linalg.cholesky(M.transpose(0,2,1)@M)
    norm=np.linalg.inv(factor).transpose(0,2,1)
    coeff=np.einsum('ij,ijk->ik',coeff,np.repeat(norm,np.diff(ptr),axis=0))
    return ptr,ids,np.ascontiguousarray(coeff),area
