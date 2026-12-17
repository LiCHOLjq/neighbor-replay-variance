"""Full-replay sensitivity on the complete incoming panel. Use from this directory."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from fractions import Fraction as F
import csv, argparse, json
from joint import snapshots, dist, program, collapse

WEIGHTS=((4,1),(1,1),(1,4))

def solve(args):
    g,u,A,B,f,reference=args
    mu=F(sum(f[v] for v in B),len(B))-F(sum(f[v] for v in A),len(A))
    X,Y=[dist(ids,A&B,f,[1,2]) for ids in (A,B)]
    V=[program(collapse(X,i),collapse(Y,i),[i+1],mu,[1])[0] for i in range(2)]
    J=[program(X,Y,[1,2],mu,[1,1],weights=w)[0] for w in WEIGHTS]
    assert J[1]-sum(V)==F(reference)
    assert all(x>=w[0]*V[0]+w[1]*V[1] for w,x in zip(WEIGHTS,J))
    assert J[0]+J[2]<=5*J[1]
    return [g,u,*map(str,V+J)]

def jobs(data):
    with open('results/frontiers.csv') as f:
        ref={(r['graph'],int(r['node'])):r['exact_gap'] for r in csv.DictReader(f)
             if r['direction']=='in' and r['score']=='log' and r['k2']=='2' and r['r1']==r['r2']=='1'}
    for g,O,N in snapshots(data,True):
        for u in sorted(O.keys()&N.keys()):
            A,B=O[u],N[u]
            if A==B or len(A&B)<2:continue
            f={v:(1+len(O.get(v,()))).bit_length()-1 for v in A|B}
            yield g,u,A,B,f,ref.pop((g,u))
    assert not ref

def verify(data):
    from validate import raw_problem
    with open('results/weights.csv') as f:
        results={(z['graph'],int(z['node'])):z for z in csv.DictReader(f)}
    error=residual=0.
    count=0
    for g,u,A,B,f,_ in jobs(data):
        if max(len(A),len(B))>7: continue
        for weights,key in [((4,1),'J41'),((1,4),'J14')]:
            v,r=raw_problem(A,B,f,(1,2),weights)((1,1))
            error=max(error,abs(float(F(results[g,u][key]))-v))
            residual=max(residual,r)
            count+=1
    assert count==212 and error<1e-8 and residual<1e-8
    stats={'independent_labeled_programs':count,'max_absolute_error_unnormalized':error,
           'max_constraint_violation':residual}
    print(stats)
    Path('results/weight_checks.json').write_text(json.dumps(stats,indent=2)+'\n')

def summarize():
    with open('results/weights.csv') as f:
        rows=list(csv.reader(f))[1:]
    assert len(rows)==len({tuple(r[:2]) for r in rows})==1198
    vals=[[F(x) for x in r[2:]] for r in rows]
    strict=[]
    for i,(a,b) in enumerate(WEIGHTS):
        sep=[a*v[0]+b*v[1] for v in vals]
        obj=[v[2+i] for v in vals]
        assert all(j>=s for j,s in zip(obj,sep))
        mask=[j>s for j,s in zip(obj,sep)]
        if strict:assert mask==strict
        strict=mask
        scale=len(rows)*(a+b)
        print((a,b),'strict',sum(mask),'separate and joint per request',float(sum(sep)/scale),float(sum(obj)/scale),
              'pooled excess (%)',float(100*(sum(obj)/sum(sep)-1)))
    z=[5*m-left-right for a,b,left,m,right in vals]
    assert min(z)>=0 and sum(strict)==1053
    print('No common minimizer at the two extreme ratios',sum(t>0 for t in z),'of',len(z))
    print('Excess of equal mix of two workloads with one common vs two tuned plans (%)',
          float(100*sum(z)/sum(v[2]+v[4] for v in vals)))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('inputs'))
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--summary',action='store_true')
    ap.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    if not opts.summary:
        with ProcessPoolExecutor(opts.workers) as pool:
            rows=list(pool.map(solve,jobs(opts.data)))
        with open('results/weights.csv','w',newline='') as f:
            out=csv.writer(f)
            out.writerow(['graph','node','V1','V2','J41','J11','J14'])
            out.writerows(rows)
    summarize()
    if opts.verify:verify(opts.data)
