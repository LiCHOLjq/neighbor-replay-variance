"""Classify the direction of an old-to-new neighborhood mean change from one batch pair.

Fixed operating rule, before inspecting task outcomes: k=2, frozen first-window
floor(log2(1+outdegree)), one sample, three labels given by the mathematical sign.
Zero is an ordinary class. All changed anchors with at most 36 batches on each
side are included. The replay-floor comparison uses the common-batch subgroup.
Optimize variance only, then a fixed random secondary cost independent of labels
and scores. Final scoring integrates over the entire labeled batch-pair law.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import load_snapshots


FILES = ("CollegeMsg.txt.gz", "email-Eu-core-temporal.txt.gz", "sx-mathoverflow-a2q.txt.gz")
FANOUT = 2
MAX_BATCHES = 36
SEED = 20261124
FLOORS = (("zero", 0.0), ("half", 0.5), ("maximum", 1.0))
LABELS = ("decrease", "neutral", "increase")


def transportation(m, n):
    ids = np.arange(m*n)
    rows = np.r_[ids // n, m + ids % n]
    matrix = coo_matrix((np.ones(2*m*n), (rows, np.tile(ids, 2))), shape=(m+n,m*n))
    # One normalization equation is redundant.
    return matrix.tocsr()[:-1], np.r_[np.full(m,1/m),np.full(n,1/n)][:-1]


def secondary_cost(dataset, node, size):
    token = f"{SEED}|{dataset}|{node}".encode()
    seed = int.from_bytes(hashlib.sha256(token).digest()[:16], "little")
    return np.random.Generator(np.random.PCG64(seed)).random(size)


def solve(cost, equality, marginal, identical, target):
    fit = linprog(cost, A_eq=equality, b_eq=marginal,
                  A_ub=csr_matrix(-identical[None,:]), b_ub=[-target],
                  bounds=(0,None), method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-9,
                           "dual_feasibility_tolerance":1e-9})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit


def plans(left, right, score_differences, tie_cost):
    m, n = len(left), len(right)
    eq, mass = transportation(m,n)
    identical = np.array([int(l == r) for l in left for r in right])
    cap = identical.sum()/max(m,n)
    raw_square = np.square(score_differences.astype(float))
    face = vstack((eq, csr_matrix(raw_square[None,:]))).tocsr()
    yield "independent", None, np.full(m*n,1/(m*n))
    computed = {}
    for name, rho in FLOORS:
        target = rho * cap
        if target not in computed:
            best = solve(raw_square,eq,mass,identical,target).fun
            # On a flat face, choose a single reproducible policy without using
            # its decision accuracy. Sorted labeled subsets fix the variable order.
            resolved = solve(tie_cost,face,np.r_[mass,best],identical,target)
            coupling = np.maximum(0,resolved.x)
            matrix = coupling.reshape(m,n)
            checks = (abs(coupling.sum()-1),
                      np.max(np.abs(matrix.sum(axis=1)-1/m)),
                      np.max(np.abs(matrix.sum(axis=0)-1/n)),
                      max(0,target-identical@coupling),
                      abs(raw_square@coupling-best))
            if max(checks)>1e-7:
                raise ArithmeticError(f"Invalid lifted policy: {checks}")
            computed[target] = coupling
        yield name, target, computed[target]


def assess(dataset,node,old,new,feature):
    left = list(itertools.combinations(sorted(old),FANOUT))
    right = list(itertools.combinations(sorted(new),FANOUT))
    old_sum = np.array([sum(feature[v] for v in s) for s in left])
    new_sum = np.array([sum(feature[v] for v in s) for s in right])
    diff = (new_sum[None,:]-old_sum[:,None]).ravel()
    tie = secondary_cost(dataset,node,len(diff))
    identity = np.array([l==r for l in left for r in right])
    raw_delta = sum(feature[v] for v in new)*len(old)-sum(feature[v] for v in old)*len(new)
    truth = (raw_delta>0)-(raw_delta<0)
    delta = raw_delta/(len(old)*len(new))
    predictions = np.sign(diff)
    cap = math.comb(len(old&new),FANOUT)/max(len(left),len(right))
    results = []
    for name,target,law in plans(left,right,diff,tie):
        pred = [float(law[predictions==value].sum()) for value in (-1,0,1)]
        second = float(law@((diff/FANOUT-delta)**2))
        if abs(law@(diff/FANOUT)-delta)>1e-7:
            raise ArithmeticError("Biased estimator under uniform margins")
        results.append(dict(dataset=dataset,anchor=node,old_degree=len(old),new_degree=len(new),
                            common=len(old&new),old_batches=len(left),new_batches=len(right),
                            truth=LABELS[truth+1],true_delta=delta,pmax=cap,policy=name,
                            required_replay=target,actual_replay=float(law[identity].sum()),
                            variance=second,accuracy=pred[truth+1],
                            predict_decrease=pred[0],predict_neutral=pred[1],predict_increase=pred[2]))
    v = [r["variance"] for r in results]
    if min(v[0]-v[1],v[2]-v[1],v[3]-v[2]) < -1e-7:
        raise ArithmeticError("Inconsistent variance order")
    return results


def summarize(rows):
    out = []
    for dataset in (*FILES, "pooled"):
        for group in ("all","replayable","no_common_batch"):
            keep = [r for r in rows if (dataset=="pooled" or r["dataset"]==dataset)
                    and (group=="all" or (r["pmax"]>0)==(group=="replayable"))]
            for label in ("all",*LABELS,"nonneutral"):
                use = [r for r in keep if label=="all" or r["truth"]==label
                       or (label=="nonneutral" and r["truth"]!="neutral")]
                for name in ("independent","zero","half","maximum"):
                    selected=[r for r in use if r["policy"]==name]
                    if not selected:
                        continue
                    columns = ("variance","actual_replay","accuracy","predict_decrease",
                               "predict_neutral","predict_increase")
                    out.append(dict(dataset=dataset,group=group,truth=label,policy=name,
                                    anchors=len(selected),
                                    **{v:mean(r[v] for r in selected) for v in columns}))
    return out


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    examples = [
        ({0,1,2},{0,1,3},[0,3,0,5]),
        ({0,1,2,3},{1,2,3,4},[0,2,4,6,0]),  # true neutral, changed IDs
        ({0,1,2},{2,3,4},[0,0,1,2,3]),
        ({0,1,2},{1,2,4},[1,1,1,1,1]),
    ]
    for a,b,f in examples:
        rows=assess("control",0,a,b,f)
        left=list(itertools.combinations(a,2))
        right=list(itertools.combinations(b,2))
        truth=np.sign(len(a)*sum(f[v] for v in b)-len(b)*sum(f[v] for v in a))
        hit=sum(np.sign(sum(f[v] for v in r)-sum(f[v] for v in l))==truth
                for l in left for r in right)/(len(left)*len(right))
        assert abs(rows[0]["accuracy"]-hit)<1e-9
        assert abs(rows[-1]["actual_replay"]-rows[-1]["pmax"])<1e-8
        if len(set(f))==1:
            assert all(abs(r["accuracy"]-1)<1e-9 and r["truth"]=="neutral" for r in rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path(__file__).resolve().parents[1]/"inputs")
    parser.add_argument("--out-dir",type=Path,default=Path(__file__).resolve().parent/"decision_results")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test()
    if args.self_test:
        print("Four labeled analytic controls passed.")
        return
    rows=[]
    counts={}
    for name in FILES:
        path=args.data_dir/name
        snapshots,info=load_snapshots(path,SEED)
        _,before,after=next(s for s in snapshots if s[0]=="temporal_halves")
        tally=Counter()
        for node in sorted(before.keys() & after.keys()):
            a,b=before[node],after[node]
            if min(len(a),len(b))<FANOUT:
                continue
            tally["degree_eligible"]+=1
            if a==b:
                tally["identical_excluded"]+=1
                continue
            tally["changed"]+=1
            has_replay=len(a&b)>=FANOUT
            tally["changed_replayable"]+=int(has_replay)
            if max(math.comb(len(a),FANOUT), math.comb(len(b),FANOUT))>MAX_BATCHES:
                tally["large_support_excluded"]+=1
                continue
            tally["evaluated"]+=1
            tally["evaluated_replayable"]+=int(has_replay)
            features={v:(1+len(before.get(v,()))).bit_length()-1 for v in a|b}
            rows.extend(assess(name,node,a,b,features))
        counts[name]=dict(tally,median_timestamp=info["median_timestamp"],
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(name,dict(tally),flush=True)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.out_dir/"per_anchor.csv",rows)
    write_csv(args.out_dir/"summary.csv",summarize(rows))
    metadata=dict(protocol=__doc__,seed=SEED,fanout=FANOUT,max_batches_per_side=MAX_BATCHES,
                  tie_break="Minimize fixed PCG64 random costs on the minimum second-moment face with sorted batch tuples. Solver highs-ds; tolerance 1e-9.",
                  counts=counts,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                  platform=platform.platform(),scoring="Finite-law integration, one paired draw per decision; no Monte Carlo.")
    (args.out_dir/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
