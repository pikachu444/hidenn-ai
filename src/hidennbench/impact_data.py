"""Read existing OpenCourant decks and held-out meshes without running FE jobs."""
import csv
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import zarr


def check(condition, label):
    if not condition:
        raise ValueError(label)


def fields(line):
    return np.array([float(line[i:i+10]) for i in range(0,len(line.rstrip()),10)])


def parse_deck(raw, meta):
    text=raw.decode('ascii').replace('\r','')
    cards={}
    for card in text.split('*')[1:]:
        name, _, data=card.partition('\n')
        cards.setdefault(name.strip(),[]).append(data.strip('\n').splitlines())
    nodes=cards['NODE'][0]
    xyz=np.fromstring(' '.join(nodes),sep=' ').reshape(-1,4)
    shell=np.fromstring(' '.join(cards['ELEMENT_SHELL'][0]),sep=' ',dtype=np.int64).reshape(-1,6)
    np.testing.assert_array_equal(xyz[:,0],np.arange(1,meta['nodes']+1))
    np.testing.assert_array_equal(shell[:,0],np.arange(1,meta['elements']+1))
    np.testing.assert_array_equal(shell[:,1],meta['part_id'])
    sets={int(g[0]):np.fromstring(' '.join(g[1:]),sep=' ',dtype=np.int64)-1 for g in cards['SET_NODE_LIST']}
    fixed=[]
    for bc in cards.get('BOUNDARY_SPC_SET',[]):
        nums=fields(bc[0])
        check(np.all(nums[2:]==1) and len(nums)==8,'partial clamp')
        fixed.extend(sets[int(nums[0])])
    np.testing.assert_array_equal(np.sort(sets[2]),np.unique(shell[shell[:,1]==2,2:])-1)
    welds=[]
    for w in meta['connectors']:
        pair=sets[w['id']]
        np.testing.assert_array_equal(pair,np.asarray(w['nodes'])-1)
        welds.append(pair)
    check(len(welds)==len(cards.get('CONSTRAINED_NODAL_RIGID_BODY',[])),'welds')
    mat=cards['MAT_PIECEWISE_LINEAR_PLASTICITY'][0]
    rho,E,nu=fields(mat[0])[1:4]
    ep,stress=fields(mat[2]),fields(mat[3])
    check(len(ep)==len(stress)==8 and np.all(np.diff(ep)>0) and np.all(np.diff(stress)>=0),'material')
    p=meta['params']
    velocity=fields(cards['INITIAL_VELOCITY'][0][1])
    np.testing.assert_allclose(velocity,[0,0,-p['velocity']],rtol=2e-6)
    for typ,key in [('SINGLE_SURFACE','friction'),('SURFACE_TO_SURFACE','wall_friction')]:
        if key in p:
            np.testing.assert_allclose(fields(cards['CONTACT_AUTOMATIC_'+typ][0][1]),p[key],rtol=2e-6)
    return dict(x=xyz[:,1:].copy(),quad=shell[:,2:]-1,part=shell[:,1],thick=np.array(meta['thickness']),
                fixed=np.asarray(fixed,dtype=int),pairs=np.asarray(welds,dtype=int).reshape(-1,2),
                material=np.r_[rho,E,nu,ep,stress],deck=hashlib.sha256(raw).hexdigest())


class Inputs:
    def __init__(self,comparison,archive):
        self.comparison=Path(comparison)
        index=self.comparison.parent/'data_v1/raw/index.csv'
        digest=hashlib.sha256(index.read_bytes()).hexdigest()
        with (self.comparison/'reports/dynamic_verified.csv').open(encoding='utf-8-sig') as f:
            audit=list(csv.DictReader(f))
        check(len(audit)==60 and {r['index_sha256'] for r in audit}=={digest},'index')
        self.index_sha=digest
        with index.open(encoding='utf-8-sig') as f:
            self.rows={r['run_id']:r for r in csv.DictReader(f) if r['split']=='test'}
        self.archive=ZipFile(archive)
        check(set(self.archive.namelist())=={k+s for k in self.rows for s in ('.json','.k')},'test IDs')

    def group(self,k):
        path=self.comparison/'work/dynamic'/self.rows[k]['example']/(k+'.zarr')
        return zarr.open_group(str(path),mode='r')

    def get(self,k):
        r=self.rows[k]
        meta=json.loads(self.archive.read(k+'.json'))
        check(meta['run_id']==k and meta['example']==r['example'] and meta['params']==json.loads(r['params']),k)
        check(meta['units']=='mm ms kg kN','units')
        a=parse_deck(self.archive.read(k+'.k'),meta)
        z=self.group(k)
        check(z.attrs['run_id']==k and z.attrs['units']==meta['units'],'Zarr')
        for field,ds in [('quad','mesh/shells'),('part','mesh/part_id'),('pairs','connectors/pairs')]:
            np.testing.assert_array_equal(a[field],z[ds][:])
        np.testing.assert_allclose(a['x'],z['mesh/coords'][:],atol=.00055,rtol=0)
        np.testing.assert_allclose(a['thick'],z['mesh/thickness'][:],rtol=1e-6)
        t=z['time'][:].astype(float)
        check(t[0]==0 and np.all(np.diff(t)>0),'frame order')
        return dict(a,params=meta['params'],parts=meta['parts'],time=t,node_part=z['mesh/node_part'][:])
