"""Construct and replay the maximum identity coupling on the minimum-variance face.

Only the small-case self-test enumerates batches. The graph replay uses integer
score sums, suffix counts, integer quantile flow, and bounded rank selection.
"""

import argparse
import bisect
import csv
import itertools
import json
import math
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiment import load_snapshots, stable_seed
from frontier import frontier


class Subsets:
    """Counts and rank selection of fixed-size subsets by integer feature sum."""

    def __init__(self, vertices, features, k):
        self.vertices = tuple(vertices)
        self.values = tuple(features[v] for v in self.vertices)
        self.k = k
        self.suffix = [None] * (len(vertices) + 1)
        end = [Counter() for _ in range(k + 1)]
        end[0][0] = 1
        self.suffix[-1] = end
        for i in reversed(range(len(vertices))):
            after = self.suffix[i + 1]
            here = [level.copy() for level in after]
            for size in range(1, min(k, len(vertices) - i) + 1):
                for score, count in after[size - 1].items():
                    here[size][score + self.values[i]] += count
            self.suffix[i] = here
        self.counts = self.suffix[0][k]

    def unrank(self, score, rank):
        """Order exclude-before-include, so all-common batches form a rank prefix."""
        if not 0 <= rank < self.counts[score]:
            raise ValueError("Rank outside score group")
        selected = []
        remaining = self.k
        for i, v in enumerate(self.vertices):
            skip = self.suffix[i + 1][remaining][score]
            if rank >= skip:
                rank -= skip
                selected.append(v)
                remaining -= 1
                score -= self.values[i]
                if not remaining:
                    break
        assert remaining == score == rank == 0
        return tuple(sorted(selected))


class Plan:
    def __init__(self, old, new, features, k):
        shared = sorted(old & new)
        self.k = k
        self.common = Subsets(shared, features, k)
        self.sides = [Subsets(sorted(side - set(shared)) + shared, features, k)
                      for side in (old, new)]
        totals = [math.comb(len(side), k) for side in (old, new)]
        self.scale = math.lcm(*totals)
        self.units = [self.scale // z for z in totals]
        counts = [side.counts for side in self.sides]
        masses = [sorted((score, count * unit) for score, count in side.items())
                  for side, unit in zip(counts, self.units)]
        self.identity = Counter()
        self.blocks = []
        i = j = used_l = used_r = 0
        while i < len(masses[0]) and j < len(masses[1]):
            x, left = masses[0][i]
            y, right = masses[1][j]
            flow = min(left - used_l, right - used_r)
            reserve = 0
            if x == y:
                reserve = min(flow, self.common.counts[x] * min(self.units))
                self.identity[x] = reserve
                if reserve:
                    self.blocks.append((x, y, True, reserve))
            if flow > reserve:
                self.blocks.append((x, y, False, flow - reserve))
            used_l += flow
            used_r += flow
            if used_l == left:
                i += 1
                used_l = 0
            if used_r == right:
                j += 1
                used_r = 0
        self.cumulative = list(itertools.accumulate(row[3] for row in self.blocks))
        assert self.cumulative[-1] == self.scale
        self.free = Fraction(sum(self.identity.values()), self.scale)
        self.cap = Fraction(sum(self.common.counts.values()), max(totals))
        self.delta = Fraction(sum(w * (y-x) for x,y,_,w in self.blocks), k*self.scale)
        second = Fraction(sum(w * (y-x)**2 for x,y,_,w in self.blocks), k*k*self.scale)
        self.var = second - self.delta**2

    def residual_pick(self, side, score, rng):
        table = self.sides[side]
        common_n = self.common.counts[score]
        total = table.counts[score]
        unit = self.units[side]
        reserved = self.identity[score]
        common_mass = unit * common_n - reserved
        ticket = rng.randrange(total * unit - reserved)
        if ticket < common_mass:
            rank = rng.randrange(common_n)
        else:
            rank = rng.randrange(common_n, total)
        return table.unrank(score, rank)

    def draw(self, rng):
        q = bisect.bisect_right(self.cumulative, rng.randrange(self.scale))
        x, y, locked, _ = self.blocks[q]
        if locked:
            a = self.common.unrank(x, rng.randrange(self.common.counts[x]))
            return a, a, x, y
        return self.residual_pick(0, x, rng), self.residual_pick(1, y, rng), x, y


def self_test():
    examples = [
        ({0,1,2,3,4},{1,2,3,4,5},[0,1,2,4,5,10],2),
        ({0,1,2,3,4},{1,2,3,4,5},[0,1,1,3,3,5],2),
        ({0,1,2,3,4},{1,2,3,4,5},[2]*6,2),
        ({0,1,2,3,4},{1,2,3,4},[3,0,1,2,2],2),
        ({0,1,2},{3,4,5},[0,1,0,1,0,1],2),
        ({0,1,2},{0,1,2},[0,1,1],2),
        ({0,1,2,3},{0,1,2,4},[0,0,2,1,2],2),
    ]
    reports = []
    for old,new,features,k in examples:
        plan = Plan(old,new,features,k)
        shared = old & new
        for tab, universe in zip([*plan.sides,plan.common],[old,new,shared]):
            want = set(itertools.combinations(sorted(universe),k))
            got = set()
            for s,n in tab.counts.items():
                for r in range(n):
                    batch = tab.unrank(s,r)
                    assert sum(features[v] for v in batch) == s
                    assert (set(batch) <= shared) == (r < plan.common.counts[s])
                    got.add(batch)
            assert got == want
        # Enumerate the full constructed joint law, independently comparing each
        # labeled batch's mass to SRSWOR and both objectives to subset-level LPs.
        joint = Counter()
        for x,y,locked,w in plan.blocks:
            mass = Fraction(w,plan.scale)
            if locked:
                for rank in range(plan.common.counts[x]):
                    batch = plan.common.unrank(x,rank)
                    joint[batch,batch] += mass/plan.common.counts[x]
                continue
            laws = []
            for side,s in enumerate((x,y)):
                t = plan.sides[side]
                c = plan.common.counts[s]
                reserve = plan.identity[s]
                law = {}
                for r in range(t.counts[s]):
                    remaining = Fraction(plan.units[side]) - (Fraction(reserve,c) if r < c else 0)
                    law[t.unrank(s,r)] = remaining / (t.counts[s]*plan.units[side]-reserve)
                assert sum(law.values()) == 1
                laws.append(law)
            for a,p in laws[0].items():
                for b,q in laws[1].items():
                    joint[a,b] += mass*p*q
        marg_l,marg_r = Counter(),Counter()
        diag = variance = Fraction(0)
        for (a,b),p in joint.items():
            marg_l[a] += p
            marg_r[b] += p
            diag += p * (a==b)
            diff = Fraction(sum(features[v] for v in b)-sum(features[v] for v in a),k)
            variance += p*(diff-plan.delta)**2
        for marg,univ in ((marg_l,old),(marg_r,new)):
            assert len(marg) == math.comb(len(univ),k)
            assert set(marg.values()) == {Fraction(1,len(marg))}
        assert diag == plan.free and variance == plan.var
        independent = frontier(old,new,k,features,[0,1],check_free=True)[0]
        assert abs(float(diag)-independent["free_copy"]) < 1e-7
        assert abs(float(variance)-independent["lp_var"]) < 1e-7
        reports.append(dict(old=sorted(old),new=sorted(new),scores=features,k=k,
                            variance=str(variance),free=str(diag),cap=str(plan.cap)))
    assert reports[0]["free"] == "0" and reports[0]["cap"] == "3/5"
    return reports


def replay(anchors, rng_seed, draws):
    dataset, k, node, old, new, values, plan = anchors
    base = dict(dataset=dataset, k=k, anchor=node)
    rng = random.Random(stable_seed(rng_seed,dataset,k,node,"replay"))
    hist = Counter()
    inclusion = [Counter(),Counter()]
    for _ in range(draws):
        a,b,x,y = plan.draw(rng)
        hist[y-x,int(a==b)] += 1
        inclusion[0].update(a)
        inclusion[1].update(b)
    ident = sum(n*locked for (diff,locked),n in hist.items())
    mean = sum(d*n for (d,_),n in hist.items()) / (k*draws)
    var = sum(n*(d/k-mean)**2 for (d,_),n in hist.items()) / (draws-1)
    mz = sum(n*(d/k-float(plan.delta))**2 for (d,_),n in hist.items())/draws
    variance_se = math.sqrt(sum(n*((d/k-float(plan.delta))**2-mz)**2 for (d,_),n in hist.items())/(draws*(draws-1)))
    marginals = []
    for side,vs in enumerate((old,new)):
        for v in sorted(vs):
            marginals.append(dict(**base,side=("old","new")[side],vertex=v,
                                  frozen_score=values[v], included=inclusion[side][v],draws=draws,
                                  empirical=inclusion[side][v]/draws,target=k/len(vs)))
    summary = dict(**base,old_degree=len(old),new_degree=len(new),common=len(old&new),
                   old_support=math.comb(len(old),k),new_support=math.comb(len(new),k),
                   draws=draws,identical=ident,max_copy=float(plan.cap),free_copy=float(plan.free),
                   empirical_copy=ident/draws,copy_mc_se=math.sqrt(float(plan.free*(1-plan.free))/draws),
                   mean_delta=float(plan.delta),empirical_mean_delta=mean,variance=float(plan.var),
                   empirical_variance=var,empirical_mse_known_delta=mz,mse_mc_se=variance_se,
                   max_abs_inclusion_error=max(abs(r["empirical"]-r["target"]) for r in marginals))
    outcomes = [dict(**base,delta_sum=d,identical_batch=i,count=n) for (d,i),n in sorted(hist.items())]
    return summary,marginals,outcomes


def write_rows(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("inputs"))
    p.add_argument("--out-dir",type=Path,default=Path("replay"))
    p.add_argument("--draws",type=int,default=8192)
    p.add_argument("--seed",type=int,default=20261123)
    p.add_argument("--fanouts",type=int,nargs="+",default=[2,4])
    p.add_argument("--max-degree",type=int,default=40)
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    checks = self_test()
    if args.self_test:
        print(json.dumps(checks,indent=2))
        return
    if args.draws < 2 or min(args.fanouts) < 1:
        p.error("Require at least two draws and positive fanouts")
    summaries,marginals,histograms,selection = [],[],[],[]
    for filename in ("CollegeMsg.txt.gz","email-Eu-core-temporal.txt.gz","sx-mathoverflow-a2q.txt.gz"):
        snapshots,_ = load_snapshots(args.data_dir/filename,args.seed)
        _,before,after = next(s for s in snapshots if s[0] == "temporal_halves")
        for k in args.fanouts:
            candidates = []
            for u in before.keys() & after.keys():
                a,b = before[u],after[u]
                if (len(a&b)>=k and a-b and b-a and max(len(a),len(b))<=args.max_degree):
                    candidates.append(u)
            candidates.sort(key=lambda u: (stable_seed(args.seed,filename,k,u,"select"),u))
            selected = None
            tries = 0
            for u in candidates:
                tries += 1
                a,b = before[u],after[u]
                scores = {v:(1+len(before.get(v,()))).bit_length()-1 for v in a|b}
                plan = Plan(a,b,scores,k)
                record = (filename,k,u,a,b,scores,plan)
                if selected is None:
                    selected = record
                if 0 < plan.free < plan.cap:
                    selected = record
                    break
            selection.append(dict(dataset=filename,k=k,eligible=len(candidates),screened=tries,
                                  selected=None if selected is None else selected[2]))
            if selected is not None:
                s,m,h = replay(selected,args.seed,args.draws)
                summaries.append(s)
                marginals.extend(m)
                histograms.extend(h)
    if not summaries:
        raise RuntimeError("No eligible changed neighborhoods")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    write_rows(args.out_dir/"summary.csv",summaries)
    write_rows(args.out_dir/"inclusion.csv",marginals)
    write_rows(args.out_dir/"outcomes.csv",histograms)
    meta = dict(seed=args.seed,draws=args.draws,fanouts=args.fanouts,max_degree=args.max_degree,
                feature="floor(log2(1+first-window outdegree)), frozen",
                rule="Mixed changes with >=k common vertices and max degree <= configured cap. Seeded hash order, first 0<free<cap; first eligible as fallback. Purposive demonstration, no prevalence inference.",
                selection=selection,exact_tests=checks)
    (args.out_dir/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(selection))


if __name__ == "__main__":
    main()
