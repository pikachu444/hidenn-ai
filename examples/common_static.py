"""Private C-HiDeNN benchmark. Reuse each archived C3D10 design and test ID."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import scipy
import zarr

from hidennbench.products import common_chidenn as ch
from hidennbench.products.housing import Housing
from hidennbench.products.chip_package import ChipPackage

ROOT = Path(__file__).resolve().parents[1]
TAGS = {'E8': ('e8_chip_warpage','E8_chip_package_warpage',ChipPackage.PARAMS),
        'E9': ('e9_housing','E9_housing_press',Housing.PARAMS)}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(example, comparison, output, ids):
    tag, folder, params = TAGS[example]
    ref = ROOT/'results'/f'{tag}_test_ccx.npz'
    aux = ROOT/'results'/f'{tag}_test.npz'
    manifest = json.loads((comparison/'reports'/f'{example}.json').read_text())
    tests = manifest['split']['test']
    if tests != [f'{example}_test_{i:04}' for i in range(40)] or sha(ref)!=manifest['ccx_sha256']:
        raise ValueError('test version')
    with np.load(ref) as z:
        mu, truth, iz = z['mu'], z['U'], int(z['iz'])
    with np.load(aux) as z:
        free = z['free']
        np.testing.assert_array_equal(z['mu'], mu)
    if free[iz]!=manifest['qoi_node_zero_based']*3+2 or truth.shape!=(40,len(free)):
        raise ValueError('QoI or free DOF mismatch')
    output.mkdir(parents=True, exist_ok=True)
    inputs = dict(reference=sha(ref), split=manifest['split_sha256'], free=sha(aux),
                  settings=ch.SETTINGS, degree=ch.DEGREE,
                  source={p.name:sha(p) for p in (Path(__file__), Path(ch.__file__),
                            ROOT/'src/hidennbench/interp/chidenn.py')})
    for i in ids:
        name = tests[i]
        dest = output/(name+'.npz')
        if dest.exists():
            with np.load(dest) as prev:
                record=json.loads(str(prev['record']))
                if record['inputs']!=inputs or record['id']!=name:
                    raise ValueError('existing result has different provenance')
                np.testing.assert_allclose(np.linalg.norm(prev['u']-truth[i])/np.linalg.norm(truth[i]),record['l2'])
            continue
        ds = zarr.open_group(str(comparison/'work/stores'/folder/(name+'.zarr')), mode='r')
        if ds.attrs['split']!='test' or ds.attrs['run_id']!=name or ds.attrs['solver']!='CalculiX 2.21 C3D10':
            raise ValueError('wrong design')
        np.testing.assert_array_equal([ds['params'].attrs[k] for k in params],mu[i])
        coords = ds['mesh/coords'][:].astype(float)
        tets = ds['mesh/tets'][:].astype(np.int64)
        part = ds['mesh/elem_part'][:]
        np.testing.assert_array_equal(ds['fields/displacement'][0].ravel()[free], truth[i].astype('f'))
        print('start',name,flush=True)
        start = time.perf_counter()
        cpu = time.process_time()
        u, stats = ch.solve(example, coords, tets, part, mu[i], free)
        elapsed = time.perf_counter()-start
        cpu_time = time.process_time()-cpu
        record = dict(inputs=inputs, id=name, seconds=elapsed, cpu_s=cpu_time,
                      process_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      environment=[platform.platform(),platform.python_version(),np.__version__,scipy.__version__],
                      design=mu[i].tolist(), coords_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
                      l2=float(np.linalg.norm(u-truth[i])/np.linalg.norm(truth[i])),
                      node=int(free[iz]//3), axis='z', qoi_um=float(u[iz]*1000),
                      reference_um=float(truth[i,iz]*1000),
                      abs_um=float(abs(u[iz]-truth[i,iz])*1000), **stats)
        with dest.open('xb') as dest_file:
            np.savez_compressed(dest_file, u=u, record=json.dumps(record,allow_nan=False))
        print('verified',name,record['l2'],record['abs_um'],stats,elapsed,cpu_time,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('examples', choices=tuple(TAGS), nargs='+')
    ap.add_argument('--comparison',type=Path, default=ROOT.parent/'crashtral/comparison')
    ap.add_argument('--out',type=Path,default=ROOT/'work/common_static')
    ap.add_argument('--cases',nargs='+',type=int,choices=range(40),default=range(40))
    args=ap.parse_args()
    for example in args.examples:
        run(example,args.comparison,args.out,args.cases)
