#!/usr/bin/env python3
"""Strong Vanilla-block matched-seed diagnostics and exact formal replay.
Only the global exploration-radius multiplier is varied. Both stages invoke
the same production wrapper and keep the original seeds and lazy Metropolis.
"""
import argparse, contextlib, csv, hashlib, io, json, math, os, statistics
import subprocess, sys, time
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['MPLBACKEND']='Agg'
import numpy as np
from adv_setting import loop_PTF_PDOCO_LR_strong as S
from adv_setting import adv_setting_common as C
from optimization_utils.BanditLogisticRegression import (
    _load_bodyfat_dataset, _compute_bounds, _build_accelerated_gossip_matrix)
from final_tuned_support import compare_results
ROOT=Path(__file__).resolve().parent
BASE='60c43cb5a9a29766a662352849b8ad1c8458ae9d'
SRC=ROOT/'replay_iotj_final_reuse'/'complete'
DATA=ROOT/'data/adv_setting/bodyfat'
TARGET='PTF-PBDOO-fixed-block-strong'
OURS='PTF-PBDOO-strong'
VERSION='strong-vanilla-final-v1'
CANDIDATES=(1.,1.25,1.5)
HORIZONS=(10000,30000,100000,300000,1000000)
FILES=[f'{e}_alpha{a}_runs.csv' for e in ('impact_epsilon_and_T','impact_topology') for a in (0,1)]
METRICS=('avg_regret_per_round','avg_loss_per_round','mse')
FIELDS=('experiment','algorithm','alpha_reg','T','num_nodes','topology','epsilon','run','seed')

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,v):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8')
    t.replace(p)

def write(p,rows):
    require(bool(rows),'Empty output '+str(p))
    t=p.with_suffix('.tmp')
    with t.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(p)

def config(r): return int(r['T']),int(r['num_nodes']),r['topology'],float(r['epsilon'])
def identity(r): return '|'.join(str(r[k]) for k in FIELDS)
def key(r,c): return identity(r)+'|'+str(float(c))
def close(a,b): return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)

def load():
    allrows={}
    for f,n in zip(FILES,(700,700,840,840)):
        rows=read(SRC/f)
        b=subprocess.check_output(['git','show',f'{BASE}:replay_iotj_final_reuse/complete/{f}'],cwd=ROOT)
        require(rows==list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline=''))),'Frozen source changed: '+f)
        require(len(rows)==n and len({identity(r) for r in rows})==n,'Bad source rows')
        errs=C.validate_run_rows(rows,expected_runs=10,base_seed=20261109)
        require(not errs,str(errs[:5]))
        allrows[f]=rows
    target=[r for rr in allrows.values() for r in rr if r['algorithm']==TARGET]
    require(len(target)==420 and len({config(r) for r in target})==42,'Bad target coverage')
    require(all(r['parameter_version']=='final-tuned-v1' and r['gossip_matrix']=='lazy-metropolis-v1' for r in target),'Wrong source version')
    diag=[r for r in target if int(r['num_nodes'])==9 and int(r['T']) in HORIZONS and int(r['run']) in (0,1,2)]
    require(len(diag)==45,'Bad diagnostic grid')
    return allrows,target,diag

def fingerprint():
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
    paths={ROOT/p for p in tracked if p.endswith('.py')}
    paths.update((Path(__file__).resolve(),DATA))
    return dict(base=BASE,version=VERSION,python=sys.version,numpy=np.__version__,
        code={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
        source={f:sha(SRC/f) for f in FILES})

def params(X,y,r,c):
    T,n,top,eps=config(r)
    L,M=S._parse_compute_bounds_output(_compute_bounds(R=10.,alpha_reg=1.,max_abs_b=float(np.max(np.abs(y)))))
    P=_build_accelerated_gossip_matrix(top,n)
    tau,xi,ct=S.fixed_block_params_strong(T=T,d=X.shape[1],n=n,epsilon=eps,alpha=1.,
        r=10.,C_norm=10.,P=P,L=L,M=M,xi_multiplier=c)
    require(tau==math.ceil(ct) and 0<xi<=9.,'Invalid fixed-block parameters')
    return dict(tau=int(tau),xi=float(xi),C_tau=float(ct),
                noise_scale=float(2*X.shape[1]**1.5*M/(eps*xi)))

def run(task):
    r,c=task
    X,y=_load_bodyfat_dataset(DATA)
    T,n,top,eps=config(r)
    p=params(X,y,r,c)
    previous=S.final_tuned_fixed_block_strong
    start=time.monotonic()
    try:
        S.final_tuned_fixed_block_strong=partial(S.fixed_block_params_strong,xi_multiplier=c)
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            _,res,mse,loss,regret=S.run_ptf_pbd02_linear_regression_strong_corollary2(
                X,y,T=T,num_nodes=n,epsilon=eps,R=10.,r=10.,alpha_reg=1.,
                network_topology=top,rng=np.random.default_rng(int(r['seed'])),
                parameter_selection='fixed_block')
    finally:
        S.final_tuned_fixed_block_strong=previous
    require(res['tau']==p['tau'] and close(res['xi'],p['xi']) and close(res['laplace_scale'],p['noise_scale']),'Actual parameter mismatch')
    return key(r,c),dict(avg_regret_per_round=float(regret),avg_loss_per_round=float(loss),mse=float(mse),
                         normalized_regret=float(regret)/n,elapsed_seconds=time.monotonic()-start,**p)

def check(v,r,p):
    require(all(math.isfinite(float(v[m])) for m in (*METRICS,'normalized_regret','elapsed_seconds')),'Invalid metric')
    require(close(v['normalized_regret'],float(v['avg_regret_per_round'])/int(r['num_nodes'])),'Normalization mismatch')
    require(all(close(v[k],x) for k,x in p.items()),'Parameter mismatch')

def init(out,manifest,tasks,ps):
    out.mkdir(parents=True,exist_ok=True)
    m=out/'manifest.json'; cp=out/'checkpoint.json'
    if m.exists(): require(json.loads(m.read_text())==manifest,'Manifest changed; use original output/code/environment')
    else:
        require(not cp.exists(),'Checkpoint without manifest')
        atomic(m,manifest)
    done=json.loads(cp.read_text()) if cp.exists() else {}
    require(set(done)<=set(tasks),'Unknown checkpoint key')
    for k,v in done.items(): check(v,tasks[k][0],ps[k])
    return done

def execute(out,tasks,ps,done,workers):
    pending=sorted((t for k,t in tasks.items() if k not in done),key=lambda t:int(t[0]['T'])*int(t[0]['num_nodes']),reverse=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(run,t):key(*t) for t in pending}
            for f in as_completed(futures):
                k,v=f.result()
                require(k==futures[f] and k not in done,'Unexpected task key')
                check(v,tasks[k][0],ps[k]);done[k]=v
                atomic(out/'checkpoint.json',done)
                print(f'{len(done)}/{len(tasks)} {k}',flush=True)
    require(set(done)==set(tasks),'Incomplete replay')

def table(tasks,ps,out):
    unique={}
    for k,(r,c) in tasks.items():
        T,n,top,eps=config(r)
        unique[(T,n,top,eps,c)]=dict(T=T,num_nodes=n,topology=top,epsilon=eps,multiplier=c,**ps[k])
    write(out/'parameter_validation.csv',[unique[k] for k in sorted(unique)])

def records(tasks,done):
    return [dict(**{f:r[f] for f in FIELDS},multiplier=c,**done[k]) for k,(r,c) in sorted(tasks.items())]

def summary(out,allrows,rs,done,candidates):
    # Seeds differ across algorithms; compare equal run-index subsets, not paired RNGs.
    def refkey(r): return (r['experiment'],*config(r),int(r['run']))
    ours={refkey(r):float(r['avg_regret_per_round'])/int(r['num_nodes'])
          for rr in allrows.values() for r in rr if r['algorithm']==OURS}
    require(len(ours)==420,'Bad proposed-method coverage')
    full=defaultdict(list)
    for k,v in ours.items(): full[k[:-1]].append(v)
    by=defaultdict(list)
    for r in rs:
        n=int(r['num_nodes'])
        for c in candidates:
            v=float(r['avg_regret_per_round'])/n if c==.75 else float(done[key(r,c)]['normalized_regret'])
            by[(c,*config(r))].append((v,ours[refkey(r)]))
    cells=[]
    for (c,T,n,top,eps),pairs in sorted(by.items()):
        a,b=zip(*pairs);m=statistics.mean(a);o=statistics.mean(b)
        cells.append(dict(multiplier=c,T=T,num_nodes=n,topology=top,epsilon=eps,num_runs=len(a),
            normalized_regret_mean=m,normalized_regret_sd=statistics.stdev(a),ours_run_index_mean=o,
            ours_run_index_sd=statistics.stdev(b),ours_full10_mean=statistics.mean(full[('impact_epsilon_and_T' if n==9 else 'impact_topology',T,n,top,eps)]),ours_win=int(o<m),ours_reduction=1-o/m if m>0 else ''))
    write(out/'summary.csv',cells)
    trends=[]
    for c in candidates:
        g=[r for r in cells if r['multiplier']==c]
        curves=defaultdict(list)
        for r in g: curves[(r['num_nodes'],r['topology'],r['epsilon'])].append((r['T'],r['normalized_regret_mean']))
        for (n,top,eps),curve in sorted(curves.items()):
            v=sorted(curve);ys=[y for _,y in v];long=[y for T,y in v if T>=100000]
            drawup=max((ys[j]/ys[i]-1 for i in range(len(ys)) for j in range(i+1,len(ys)) if ys[i]>0),default=0.)
            trends.append(dict(multiplier=c,num_nodes=n,topology=top,epsilon=eps,
                first_T=v[0][0],last_T=v[-1][0],first_regret=ys[0],last_regret=ys[-1],
                endpoint_reduction=1-ys[-1]/ys[0],long_endpoint_reduction=1-long[-1]/long[0],
                adjacent_increases=sum(b>a for a,b in zip(ys,ys[1:])),max_drawup=max(0.,drawup)))
    write(out/'curve_trends.csv',trends)
    checks=[]
    for c in candidates:
        g=[r for r in cells if r['multiplier']==c]
        grid={ (r['T'],r['epsilon']):r['normalized_regret_mean'] for r in g if r['num_nodes']==9 }
        Ts=sorted({T for T,e in grid})
        topo={(r['T'],r['topology']):r['normalized_regret_mean'] for r in g if r['num_nodes']==36}
        topoTs=sorted({T for T,_ in topo})
        long=[r for r in g if r['T']>=100000]
        checks.append(dict(multiplier=c,epsilon_order_correct=sum(grid[T,.1]>=grid[T,1.]>=grid[T,10.] for T in Ts),
            epsilon_order_total=len(Ts),epsilon_max_inversion=max([0.]+[grid[T,b]/grid[T,a]-1 for T in Ts for a,b in ((.1,1.),(1.,10.))]),
            topology_order_correct=sum(topo[T,'cycle']<=topo[T,'grid']<=topo[T,'complete'] for T in topoTs),
            topology_order_total=len(topoTs),ours_wins=sum(r['ours_win'] for r in g),settings=len(g),
            ours_long_wins=sum(r['ours_win'] for r in long),long_settings=len(long),
            ours_long_min_reduction=min(r['ours_reduction'] for r in long),
            ours_long_mean_reduction=statistics.mean(r['ours_reduction'] for r in long)))
    write(out/'candidate_comparison.csv',checks)

def audit(out,target):
    checks=[]
    for r in target:
        if int(r['num_nodes'])==9 and int(r['T'])==1000 and int(r['run'])==0:
            _,v=run((r,.75))
            ok=all(math.isclose(float(v[m]),float(r[m]),rel_tol=1e-8,abs_tol=1e-8) for m in METRICS)
            checks.append(dict(identity=identity(r),passed=ok,archived_regret=r['avg_regret_per_round'],reproduced_regret=v['avg_regret_per_round']))
    require(len(checks)==3,'Wrong audit count')
    write(out/'archive_reproduction.csv',checks)
    require(all(x['passed'] for x in checks),'Original 0.75 replay mismatch; STOP')

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--stage',choices=('diagnose','formal'),required=True)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--diagnostic',type=Path)
    a.add_argument('--selected',type=float,choices=CANDIDATES)
    a.add_argument('--workers',type=int,choices=range(1,5),default=4)
    a.add_argument('--validate-only',action='store_true')
    args=a.parse_args();out=args.output.resolve()
    require(out!=ROOT and out!=SRC and SRC not in out.parents and out not in SRC.parents,'Output must be separate')
    allrows,target,diag=load();fp=fingerprint()
    X,y=_load_bodyfat_dataset(DATA)
    dt={key(r,c):(r,c) for r in diag for c in CANDIDATES}
    dp={k:params(X,y,r,c) for k,(r,c) in dt.items()}
    dm=dict(**fp,stage='diagnose',candidates=list(CANDIDATES),count=135)
    require(len(dt)==135,'Wrong diagnostic count')
    if args.stage=='diagnose':
        done=init(out,dm,dt,dp);table(dt,dp,out)
        print(f'Diagnose: total=135 completed={len(done)} remaining={135-len(done)}',flush=True)
        if args.validate_only: return
        audit(out,target)
        execute(out,dt,dp,done,args.workers)
        require(fingerprint()==fp,'Source or code changed during run')
        write(out/'runs.csv',records(dt,done))
        summary(out,allrows,diag,done,(.75,*CANDIDATES))
        print('PASS: 135 candidate runs; no automatic parameter selection.',flush=True)
        return
    require(args.selected is not None and args.diagnostic is not None,'Formal requires --selected and --diagnostic')
    d=args.diagnostic.resolve();c=args.selected
    require(d!=out and d not in out.parents and out not in d.parents,'Separate diagnostic/formal output')
    require(json.loads((d/'manifest.json').read_text())==dm,'Diagnostic provenance differs')
    dc=json.loads((d/'checkpoint.json').read_text())
    require(set(dc)==set(dt),'Incomplete diagnostics')
    for k,v in dc.items(): check(v,dt[k][0],dp[k])
    rr=read(d/'runs.csv')
    require(len(rr)==135 and {key(r,r['multiplier']) for r in rr}==set(dt),'Diagnostic CSV coverage mismatch')
    for r in rr:
        k=key(r,r['multiplier']);check(r,dt[k][0],dp[k])
        require(all(close(r[m],dc[k][m]) for m in (*METRICS,'normalized_regret')),'Diagnostic CSV/checkpoint mismatch')
    audit_rows=read(d/'archive_reproduction.csv')
    require(len(audit_rows)==3 and all(r['passed']=='True' and math.isclose(float(r['archived_regret']),float(r['reproduced_regret']),rel_tol=1e-8,abs_tol=1e-8) for r in audit_rows),'Reproduction audit failed')
    tasks={key(r,c):(r,c) for r in target}
    ps={k:params(X,y,r,c) for k,(r,c) in tasks.items()}
    reused={k:v for k,v in dc.items() if k in tasks}
    require(len(reused)==45 and len(tasks)==420,'Wrong reuse count')
    manifest=dict(**fp,stage='formal',selected=c,count=420,reused=45,
                  diagnostic={f:sha(d/f) for f in ('manifest.json','checkpoint.json','runs.csv','parameter_validation.csv','archive_reproduction.csv')})
    done=init(out,manifest,tasks,ps)
    for k,v in reused.items():
        require(k not in done or all(close(done[k][m],v[m]) for m in METRICS),'Formal checkpoint conflicts with reused data')
        done[k]=v
    atomic(out/'checkpoint.json',done)
    write(out/'reuse_audit.csv',[dict(identity=k,**v) for k,v in sorted(reused.items())])
    table(tasks,ps,out)
    print(f'Formal: total=420 reused=45 completed={len(done)} remaining={420-len(done)}',flush=True)
    if args.validate_only: return
    execute(out,tasks,ps,done,args.workers)
    require(fingerprint()==fp and all(sha(d/f)==h for f,h in manifest['diagnostic'].items()),'Source changed during run')
    write(out/'target_runs.csv',records(tasks,done))
    summary(out,allrows,target,done,(.75,c))
    dest=out/'complete';dest.mkdir(exist_ok=True)
    changed=unchanged=0
    for f,rows in allrows.items():
        merged=[]
        for r in rows:
            new=dict(r)
            if r['algorithm']==TARGET:
                new.update({m:done[key(r,c)][m] for m in METRICS})
                new['parameter_version']=VERSION+'-xi'+str(c);changed+=1
            else: unchanged+=1
            merged.append(new)
        write(dest/f,merged)
        actual=read(dest/f)
        for old,new in zip(rows,actual):
            if old['algorithm']==TARGET:
                require(all(old[k]==new[k] for k in old if k not in (*METRICS,'parameter_version')),'Identity changed')
            else: require(old==new,'Frozen record changed')
        errs=C.validate_run_rows(actual,expected_runs=10,base_seed=20261109)
        require(not errs,str(errs[:5]))
        C.recompute_summary_only(dest/f,dest/f.replace('_runs.csv','_summary.csv'))
    require((changed,unchanged)==(420,2660),'Bad merge count')
    compare_results(SRC,dest,out/'comparison',FILES)
    subprocess.run([sys.executable,str(ROOT/'redraw_figures.py'),str(dest),str(out/'figures')],cwd=ROOT,check=True)
    atomic(out/'final_audit.json',dict(total=3080,replaced=420,unchanged=2660,reused=45,newly_computed=375,selected=c))
    print('PASS: 3080 total; 2660 unchanged; 45 reused; 375 newly computed.',flush=True)

if __name__=='__main__': main()
