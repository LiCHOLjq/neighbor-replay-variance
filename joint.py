"""Across-snapshot transport over marked prefix trajectories. Python 3.12."""
import argparse, csv, gzip, hashlib, json, math, itertools, statistics, time, os
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy import __version__ as scipy_version
DATA={'CollegeMsg':'CollegeMsg.txt.gz','Email-Eu':'email-Eu-core-temporal.txt.gz','MathOverflow':'sx-mathoverflow-a2q.txt.gz'}
HASH=['50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa','f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6','1e160dcd3e685f7467f4869451899bae0299016080ae994895a900b57812ca78']
def snapshots(directory, incoming):
    for (name,file),sha in zip(DATA.items(),HASH):
        path=directory/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        E=[tuple(map(int,l.split()[:3])) for l in gzip.open(path,'rt') if l.strip() and not l.startswith(('#','%'))]
        mid=statistics.median(t for u,v,t in E if u!=v)
        old,new=defaultdict(set),defaultdict(set)
        for u,v,t in E:
            if u==v: continue
            if incoming: u,v=v,u
            (old if t<mid else new)[u].add(v)
        yield name,old,new

def dist(N,C,f,K,full=False):
    counts=Counter((int(v in C),f[v]) for v in N)
    out=Counter()
    def gen(path,n):
        if len(path)==K[-1]:
            if full: out[path]+=n
            else: out[tuple(signature(path,k) for k in K)]+=n
            return
        for tok,cnt in counts.items():
            if cnt:
                counts[tok]-=1
                gen(path+(tok,),n*cnt)
                counts[tok]+=1
    gen((),1)
    assert sum(out.values())==math.perm(len(N),K[-1])
    return out

def signature(path,k):
    z=path[:k]
    return (sum(s for c,s in z), tuple(sorted(s for c,s in z)) if all(c for c,s in z) else ())

def program(L,R,K,mu,ratios,full=False,weights=None):
    # Integer weights preserve the exact scaling used for endpoint certificates.
    if weights is None: weights=(1,)*len(K)
    if len(weights)!=len(K) or any(type(w) is not int or w<=0 for w in weights):
        raise ValueError("Supply one positive integer weight per length")
    x,y=list(L),list(R)
    m,n=len(x),len(y)
    a,b=sum(L.values()),sum(R.values())
    den=math.lcm(a,b)
    D=math.lcm(*K)**2
    assert den<2**52
    supply=np.array([v*(den//a) for v in L.values()]+[v*(den//b) for v in R.values()],dtype=np.int64)
    aa=[[signature(p,k) for p in x] if full else [p[i] for p in x] for i,k in enumerate(K)]
    bb=[[signature(p,k) for p in y] if full else [p[i] for p in y] for i,k in enumerate(K)]
    allowed=np.ones((m,n),bool)
    cost=np.zeros((m,n),np.int64)
    tags=[]
    for i,k in enumerate(K):
        A,B=aa[i],bb[i]
        code={():0}
        def encode(v):return np.array([code.setdefault(h,len(code)) for _,h in v])
        l,r=encode(A),encode(B)
        tag=(l[:,None]==r)&(l[:,None]>0)
        cap=min(np.sum(supply[:m][l>0]),np.sum(supply[m:][r>0]))
        ca=np.array([u for u,_ in A])[:,None]
        cb=np.array([u for u,_ in B])
        cost+=(ca-cb)**2*(weights[i]*(D//(k*k)))
        if ratios[i]==1:
            restrict=(l[:,None]>0) if a>=b else (r[None,:]>0)
            allowed &= (~restrict)|tag
        elif ratios[i]>0:
            tags.append((tag,ratios[i]*cap))
    ii,jj=np.where(allowed)
    N=len(ii)
    idx=np.arange(N)
    matrix=coo_matrix((np.ones(2*N),(np.r_[ii,m+jj],np.tile(idx,2))),shape=(m+n,N)).tocsr()
    obj=cost[ii,jj]
    ub=csr_matrix(np.array([-g[ii,jj].astype(float) for g,_ in tags])) if tags else None
    rhs=np.array([-float(p) for _,p in tags]) if tags else None
    fit=linprog(obj,A_eq=matrix,b_eq=supply,A_ub=ub,b_ub=rhs,method='highs-ds',
                options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    if not fit.success:raise RuntimeError(fit.message)
    v=fit.x
    if tags:
        assert np.max(abs(matrix@v-supply))<=1e-6 and np.max(ub@v-rhs)<=1e-6
        variance=fit.fun/(D*den)-sum(weights)*float(mu**2)
    else:
        z=np.rint(v).astype(np.int64)
        u=np.rint(fit.eqlin.marginals).astype(np.int64)
        assert z.min()>=0 and np.array_equal(matrix@z,supply)
        assert (u[ii]+u[m+jj]<=obj).all()
        total=sum(int(obj[p])*int(z[p]) for p in np.flatnonzero(z))
        assert total==sum(int(c)*int(d) for c,d in zip(supply,u))
        variance=Q(total,den*D)-sum(weights)*mu**2
        assert variance>=0
    path=[[x[ii[p]],y[jj[p]],float(v[p]/den)] for p in np.flatnonzero(v>0)] if full else None
    return variance,path,m*n

def collapse(H,i):
    h=Counter()
    for p,n in H.items(): h[(p[i],)]+=n
    return h

def case(args):
    name,u,A,B,f,K,mode,enc,service=args
    mu=Q(sum(f[i] for i in B),len(B))-Q(sum(f[i] for i in A),len(A))
    C=A&B
    start=time.perf_counter()
    L,R=[dist(s,C,f,K) for s in (A,B)]
    init=time.perf_counter()-start
    vals={}
    out=[]
    for r in ((1,1),(0,0),(1,0),(0,1),(.5,.5)):
        t=time.perf_counter()
        joint,_,cells=program(L,R,K,mu,r)
        joint_time=time.perf_counter()-t
        for i,k in enumerate(K):
            if (i,r[i]) not in vals:
                vals[i,r[i]]=program(collapse(L,i),collapse(R,i),[k],mu,[r[i]])[0]
        v=[vals[i,r[i]] for i in range(2)]
        gap=joint-sum(v)
        assert gap>=-1e-7
        out.append(dict(graph=name,node=u,direction=mode,score=enc,k1=K[0],k2=K[1],a=len(A),b=len(B),c=len(C),
          r1=r[0],r2=r[1],first=float(v[0]),second=float(v[1]),sep=float(sum(v)),joint=float(joint),
          gap=float(gap),strict=int(gap>1e-8 if .5 in r else gap>0),certified=int(.5 not in r),
          exact_gap=str(gap) if .5 not in r else '',cells=cells,ordered_cells=math.perm(len(A),K[-1])*math.perm(len(B),K[-1]),
          hist_ms=1000*init,lp_ms=1000*joint_time))
    plan=None
    if service:
        def pairs(s):return [[i,f[i]] for i in sorted(s)]
        plan=dict(dataset=name,node=u,A=pairs(A),B=pairs(B))
        for lab,T,tar in [('one',[1],out[0]['first']),('two',[2],out[0]['second']),('joint',[1,2],out[0]['joint'])]:
            t=time.perf_counter()
            a,b=[dist(s,C,f,T,True) for s in (A,B)]
            v,paths,_=program(a,b,T,mu,[1]*len(T),True)
            assert abs(float(v)-tar)<1e-10
            plan[lab]=paths
            plan[lab+'_ms']=1000*(time.perf_counter()-t)
    return out,plan

def jobs(data):
    for incoming in [True,False]:
        for graph,old,new in snapshots(data,incoming):
            eligible=sorted(u for u in old.keys()&new.keys() if old[u]!=new[u] and len(old[u]&new[u])>=2)
            panel=sorted((u for u in eligible if max(len(old[u]),len(new[u]))<=16),
              key=lambda u:hashlib.sha256(f'913|{graph}|{u}'.encode()).digest())[:16]
            for u in eligible:
                A,B=old[u],new[u]
                d=max(len(A),len(B))
                if incoming:
                    cfg=[((1,2),'log')]
                    if d<=12 and len(A&B)>=4: cfg.append(((2,4),'log'))
                    if d<=12:cfg.append(((1,2),'cap'))
                elif 4<=len(A)==len(B)<=8:cfg=[((1,2),'cap'),((1,2),'log')]
                else:continue
                for K,enc in cfg:
                    f={i:(len(old.get(i,()))+1).bit_length()-1 if enc=='log' else min(31,len(old.get(i,()))) for i in A|B}
                    yield graph,u,A,B,f,K,'in' if incoming else 'out',enc,incoming and u in panel and K==(1,2) and enc=='log'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('inputs'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    work=list(jobs(args.data))
    work.sort(key=lambda j: (not j[-1],j[5][-1],j[6],max(len(j[2]),len(j[3]))))
    n=sum(int(t[-1]) for t in work)
    print(len(work),n,np.__version__,scipy_version,flush=True)
    plans=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.out/'frontiers.csv').open('w',newline='') as file:
        for i,(rows,plan) in enumerate(pool.map(case,work)):
            if i==0:
                w=csv.DictWriter(file,fieldnames=list(rows[0]))
                w.writeheader()
            w.writerows(rows)
            if plan: plans.append(plan)
            if i+1==n: (args.out/'plans.json').write_text(json.dumps(plans))
            if i%50==0: print(i,flush=True); file.flush()
    print('Complete',len(work),flush=True)
