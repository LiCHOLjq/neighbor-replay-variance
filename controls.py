"""Exact independent and shared-priority reference values for incoming lengths 1,2."""
import csv, math, itertools
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from joint import snapshots

def counts(a,b,c,k):
    # Count common draws in each prefix. The union order induces a shared
    # permutation of C, independent of the two private permutations.
    out=Counter()
    def step(i,x,y,w):
        # consumed i common IDs, x from A only, y from B only
        if i+x==k or i+y==k:
            afirst=i+x==k
            n=(b-i-y) if afirst else (a-i-x)
            need=k-(i+y if afirst else i+x)
            for z in range(need+1):
                h=Q(math.comb(c-i,z)*math.comb(n-c+i,need-z),math.comb(n,need))
                if h: out[(i,i+z) if afirst else (i+z,i)]+=w*h
            return
        n=a+b-c-i-x-y
        if c>i:step(i+1,x,y,w*Q(c-i,n))
        if a-c>x:step(i,x+1,y,w*Q(a-c-x,n))
        if b-c>y:step(i,x,y+1,w*Q(b-c-y,n))
    step(0,0,0,Q(1))
    assert sum(out.values())==1
    return out

def calc(A,B,f,k):
    C=A&B
    a,b,c=map(len,(A,B,C))
    avg=lambda s: Q(sum(f[v] for v in s),len(s)) if s else Q(0)
    def s2(s):
        m=avg(s)
        return sum((f[v]-m)**2 for v in s)/(len(s)-1)
    ind=(Q(1,k)-Q(1,a))*s2(A)+(Q(1,k)-Q(1,b))*s2(B)
    mc,ma,mb=avg(C),avg(A-C),avg(B-C)
    prod=0
    sc=s2(C)
    law=counts(a,b,c,k)
    for (i,j),p in law.items():
        prod+=p*((i*mc+(k-i)*ma)*(j*mc+(k-j)*mb)+(min(i,j)-Q(i*j,c))*sc)/k**2
    assert law[k,k]==Q(math.comb(c,k),math.comb(a+b-c,k))
    prior=ind-2*(prod-avg(A)*avg(B))
    assert prior>=0
    if len(A|B)<=6:
        def loss(path):
            def one(X):return Q(sum([f[v] for v in path if v in X][:k]),k)-avg(X)
            return (one(B)-one(A))**2
        assert prior==sum(loss(x) for x in itertools.permutations(A|B))/math.factorial(len(A|B))
    return ind,prior

def main():
    rows=[]
    for g,old,new in snapshots(Path('inputs'),True):
        for u in sorted(old.keys()&new.keys()):
            A,B=old[u],new[u]
            if A==B or len(A&B)<2:continue
            f={v:(1+len(old.get(v,()))).bit_length()-1 for v in A|B}
            I1,P1=calc(A,B,f,1)
            I2,P2=calc(A,B,f,2)
            rows.append(dict(graph=g,node=u,independent=float(I1+I2),priority=float(P1+P2),
                ind1=str(I1),ind2=str(I2),prio1=str(P1),prio2=str(P2),brute=int(len(A|B)<=6)))
    assert len(rows)==1198
    with open('results/controls.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),sum(t['brute'] for t in rows))
if __name__=='__main__':main()
