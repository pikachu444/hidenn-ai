import numpy as np
from hidennbench.shell_patch import derivatives


def test_surface_patch():
    x=np.array([[i+.2*j,j,.3*i] for j in range(5) for i in range(5)])
    q=np.array([[i,i+1,i+6,i+5] for i in range(20) if i%5!=4])
    ptr,idx,g,area=derivatives(x,q)
    assert len(idx)>len(q)*4
    np.testing.assert_allclose(np.add.reduceat(g,ptr[:-1]),0,atol=1e-11)
    a=np.add.reduceat(x[idx,:,None]*g[:,None,:],ptr[:-1],axis=0)
    np.testing.assert_allclose(a.transpose(0,2,1)@a,np.tile(np.eye(2),(len(q),1,1)),atol=1e-10)
    normal=np.cross(a[:,0:,0],a[:,0:,1])
    np.testing.assert_allclose(normal*area[:,None],np.tile([-.3,.06,1.],(len(q),1)),atol=1e-9)
