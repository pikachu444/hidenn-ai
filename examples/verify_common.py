"""Re-score saved physical solutions independently against the original test arrays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

import numpy as np
from hidennbench.impact_data import Inputs, check
from common_static import TAGS, ROOT, sha


def statics(e,comparison,work):
    manifest=json.loads((comparison/'reports'/f'{e}.json').read_text())
    root=ROOT/'results'
    tag=TAGS[e][0]
    ref=root/f'{tag}_test_ccx.npz'
    aux=root/f'{tag}_test.npz'
    hashes=sha(ref),sha(aux)
    check(hashes[0]==manifest['ccx_sha256'],'reference')
    with np.load(ref) as z:
        u,mu,iz=z['U'],z['mu'],int(z['iz'])
    with np.load(aux) as z:
        free=z['free']
    records=[]
    for i,k in enumerate(manifest['split']['test']):
        f=work/'common_static'/(k+'.npz')
        if not f.exists():
            continue
        with np.load(f) as z:
            v=z['u']
            r=json.loads(str(z['record']))
        check(r['id']==k and r['inputs']['split']==manifest['split_sha256'],'split')
        check((r['inputs']['reference'],r['inputs']['free'])==hashes,'test source')
        check(3*r['node']+2==free[iz] and r['axis']=='z','axis')
        check(v.shape==u[i].shape and np.isfinite(v).all() and r['residual']<1e-6,'solution')
        np.testing.assert_array_equal(mu[i],r['design'])
        delta=v-u[i]
        relative=np.sqrt(np.sum(delta*delta)/np.sum(u[i]*u[i]))
        error=1e3*abs(delta[iz])
        np.testing.assert_allclose([relative,error,1e3*v[iz]],[r['l2'],r['abs_um'],r['qoi_um']],rtol=1e-10)
        records.append(dict(example=e,run_id=k,sha256=sha(f),l2=float(relative),abs_um=float(error),
                            residual=r['residual'],constraint_trace_um=1e3*r['fixed_trace_max_mm'],
                            wall_s=r['seconds'],cpu_s=r['cpu_s'],process_peak_KiB=r['process_peak_KiB']))
    return records


def dynamic(data,e,work):
    records=[]
    for k in data.rows:
        if k[:3]!=e:
            continue
        f=work/'common_impact'/(k+'.npz')
        if not f.exists():
            continue
        with np.load(f) as z:
            v,t,diag=z['u'],z['time'],z['diag']
            r=json.loads(str(z['record']))
        src=data.group(k)
        u=src['fields/displacement'][:].astype(float)
        np.testing.assert_array_equal(t,src['time'][:])
        check(r['deck']==hashlib.sha256(data.archive.read(k+'.k')).hexdigest(),'deck')
        check(k==r['id'] and r['index']==data.index_sha and r['nodes']==len(u[0]),'origin')
        check(v.shape==u.shape and len(t)==len(v) and np.isfinite(v).all(),'fields')
        check(np.isfinite(diag).all() and np.all(np.diff(diag[:,0])>0),'integration')
        check(r['steps']==diag[-1,0] and np.all(diag[1:,8]>0) and diag[:,8].max()<1.25,'energy')
        np.testing.assert_array_equal(v[0],u[0])
        n=(len(t)-1)*len(u[0])
        sq=np.sum((v[1:]-u[1:])**2)
        rmse=np.sqrt(sq/(3*n))
        def peak(x):
            mag=np.linalg.norm(x[1:],axis=2).max(axis=1)
            return mag.max(),t[1:][np.argmax(mag)]
        a,ta=peak(u)
        b,tb=peak(v)
        h=r['history']
        pk=h['max_nodal_magnitude_mm']
        np.testing.assert_allclose([rmse,a,b,tb-ta],[h['rmse_mm'],pk['reference'],pk['prediction'],pk['shift_ms']],rtol=1e-9)
        records.append(dict(example=e,run_id=k,sha256=sha(f),node_frames=n,rmse_mm=float(rmse),
                            peak_abs_mm=float(abs(b-a)),time_abs_ms=float(abs(tb-ta)),
                            energy_min=float(diag[1:,8].min()),energy_max=float(diag[1:,8].max()),
                            tool_overlap_mm=float(diag[-1,6]),
                            self_overlap_fraction=r.get('max_self_overlap_fraction'),
                            wall_s=r['wall_s'],cpu_s=r['cpu_s'],process_peak_KiB=r['peak_KiB']))
    return records


def summarize(rows):
    def avg(k):
        return st.mean(r[k] for r in rows)
    info=dict(count=len(rows),cpu_s=avg('cpu_s'),wall_s=avg('wall_s'),
              peak_KiB=max(r['process_peak_KiB'] for r in rows))
    if 'l2' in rows[0]:
        info.update(l2_pct=100*avg('l2'),mae_um=avg('abs_um'),max_residual=max(r['residual'] for r in rows),
                    max_trace_um=max(r['constraint_trace_um'] for r in rows))
    else:
        info.update(rmse_mm=float(np.sqrt(np.average([r['rmse_mm']**2 for r in rows],
                                                  weights=[r['node_frames'] for r in rows]))),
                    peak_mae_mm=avg('peak_abs_mm'),time_mae_ms=avg('time_abs_ms'),
                    peak_tool_overlap_mm=max(r['tool_overlap_mm'] for r in rows),
                    peak_self_overlap_fraction=max(r['self_overlap_fraction'] or 0 for r in rows),
                    lowest_energy_ratio=min(r['energy_min'] for r in rows),highest_energy_ratio=max(r['energy_max'] for r in rows))
    return info


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('examples',nargs='+')
    ap.add_argument('--comparison',type=Path,default=ROOT.parent/'crashtral/comparison')
    ap.add_argument('--work',type=Path,default=ROOT/'work')
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    source=Inputs(args.comparison,args.work/'opencourant_test_inputs.zip')
    for e in args.examples:
        static=e in TAGS
        rows=statics(e,args.comparison,args.work) if static else dynamic(source,e,args.work)
        expected=40 if static else len([k for k in source.rows if k[:3]==e])
        check(expected>0,'unknown example')
        if not rows:
            print(e,0,expected)
            continue
        summary=summarize(rows)
        print(e,expected,json.dumps(summary),flush=True)
        if args.save:
            check(len(rows)==expected,'partial results')
            path=args.comparison/'reports'/('chidenn_'+e+'.csv')
            if path.exists():
                with path.open(encoding='utf-8-sig') as f:
                    check([r['sha256'] for r in csv.DictReader(f)]==[r['sha256'] for r in rows],'archive mismatch')
            else:
                with path.open('x',encoding='utf-8-sig',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
