"""Best fixed injection followed by restriction. No optimizer is required."""
from joint import snapshots
from fractions import Fraction as F
from pathlib import Path
from itertools import permutations
from statistics import mean
import csv, math

def variance(t,k):
    n=len(t)
    return (F(1,k)-F(1,n))*sum((v-mean(t))**2 for v in t)/(n-1)

def cost(S,L,f):
    m,n=len(S),len(L)
    if m>n: return cost(L,S,f)
    left=[F(f[v]) for v in S]
    right=[F(f[v]) for v in L]
    av=mean(left)
    weights=sorted(f[v]-av for v in S-L)+[F(0)]*(n-m)
    values=sorted(f[v] for v in L-S)
    dot=sum((f[v]-av)*f[v] for v in S&L)+sum(w*v for w,v in zip(sorted(weights),values))
    return sum(variance(left,k)+variance(right,k)-2*F(m,n)*(F(1,k)-F(1,m))*dot/(m-1) for k in (1,2))

def brute(S,L,f):
    if len(S)>len(L):return brute(L,S,f)
    delta=F(sum(f[v] for v in L),len(L))-F(sum(f[v] for v in S),len(S))
    values=[]
    for assignment in permutations(L-S,len(S-L)):
        inv={v:v for v in S&L}
        inv.update(zip(assignment,S-L))
        var=0
        for p in permutations(L):
            q=[inv[v] for v in p if v in inv]
            var+=sum((F(sum(f[v] for v in p[:k])-sum(f[v] for v in q[:k]),k)-delta)**2 for k in (1,2))
        values.append(var/math.factorial(len(L)))
    return min(values)

def main():
    out=Path('results')
    with (out/'frontiers.csv').open() as h:
        ref={(r['graph'],int(r['node'])):r for r in csv.DictReader(h)
             if r['direction']=='in' and r['score']=='log' and r['k2']=='2' and r['r1']==r['r2']=='1'}
    rows=[]
    for g,a,b in snapshots(Path("inputs"),True):
        for i in sorted(a.keys()&b.keys()):
            if (g,i) not in ref:continue
            S,L=a[i],b[i]
            f={v:(1+len(a.get(v,()))).bit_length()-1 for v in S|L}
            w=cost(S,L,f)
            check=max(len(S),len(L))<=5
            if check:assert w==brute(S,L,f)
            row=ref[g,i]
            j=float(row['joint'])
            assert float(w)>=j-1e-9
            rows.append(dict(graph=g,node=i,projection=float(w),exact=str(w),joint=j,
                         strict=int(float(w)>j+1e-9),brute=int(check)))
    assert len(rows)==len(ref)
    with (out/'projection.csv').open('w',newline='') as h:
        fc=csv.DictWriter(h,fieldnames=rows[0])
        fc.writeheader()
        fc.writerows(rows)
    print(len(rows),sum(t['brute'] for t in rows),sum(t['strict'] for t in rows),mean(t['projection'] for t in rows))

if __name__=='__main__':main()
