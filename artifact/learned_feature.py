"""Forward-time sensitivity analysis for a frozen, learned scalar neighbor feature."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from experiment import load_snapshots
from histograms import endpoints, get_hist


def covariates(events, start, stop):
    records = defaultdict(lambda: [0, 0, set(), set(), start])
    for u, v, t in events:
        if start <= t < stop:
            left, right = records[u], records[v]
            left[0] += 1
            right[1] += 1
            left[2].add(v)
            right[3].add(u)
            left[4] = max(t, left[4])
            right[4] = max(t, right[4])
    return {u: [math.log1p(a), math.log1p(b), math.log1p(len(c)), math.log1p(len(d)),
                (last - start) / max(1, stop - start)] for u, (a, b, c, d, last) in records.items()}


def auc(y, pred):
    n = sum(y)
    return float((sum(rankdata(pred)[y]) - n * (n + 1) / 2) / (n * (len(y) - n)))


def analyze(path):
    with gzip.open(path, 'rt') as f:
        events = [tuple(map(int, line.split())) for line in f if line.strip() and not line.startswith('#')]
    events = [e for e in events if e[0] != e[1]]
    times = [e[2] for e in events]
    start, q1, mid, q3 = min(times), *np.quantile(times, [.25, .5, .75])
    train, now = covariates(events, start, q1), covariates(events, q1, mid)
    train_labels = {u for u, _, t in events if q1 <= t < mid}
    test_labels = {u for u, _, t in events if mid <= t < q3}
    x = np.array(list(train.values()))
    y = np.array([u in train_labels for u in train])
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1

    def design(values):
        return np.column_stack([np.ones(len(values)), (np.asarray(values) - mean) / sd])

    X = design(x)
    def loss(w):
        z = X @ w
        obj = np.sum(np.logaddexp(0, z) - y * z) + .5 * (w[1:] @ w[1:])
        grad = X.T @ (expit(z) - y) + np.r_[0., w[1:]]
        return obj, grad

    optim = minimize(loss, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B')
    if not optim.success:
        raise RuntimeError(optim.message)
    score = dict(zip(now, expit(design(list(now.values())) @ optim.x)))
    labels = np.array([u in test_labels for u in now])
    diagnostic = dict(train=len(train), positives_train=int(sum(y)), test=len(now),
                      positives_test=int(sum(labels)), test_auc=auc(labels, list(score.values())),
                      outdegree_auc=auc(labels, [values[2] for values in now.values()]),
                      cuts=list(map(float, (q1, mid, q3))), weights=optim.x.tolist(),
                      mean=mean.tolist(), sd=sd.tolist())
    cold = float(expit((design([[0] * 5]) @ optim.x)[0]))
    diagnostic['cold_probability'] = cold
    snapshots, _ = load_snapshots(path, 1729)
    _, old, new = snapshots[0]
    vertices = set().union(*(neighbors for graph in (old, new) for neighbors in graph.values()))
    feature = {v: int(np.rint(31 * score.get(v, cold))) for v in vertices}
    rows = []
    for node in sorted(old.keys() & new.keys()):
        a, b = old[node], new[node]
        sizes = [k for k in (2, 4, 8) if k <= min(len(a), len(b))]
        if not sizes:
            continue
        left, right, common = get_hist(a, b, feature, sizes)
        for k in sizes:
            rows.append(dict(dataset=path.name, node=node, k=k, changed=int(a != b),
                             **endpoints(left[k], right[k], common[k], k)))
    return diagnostic, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', nargs='+', required=True, type=Path)
    parser.add_argument('--outdir', required=True, type=Path)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    metadata = {}
    with (args.outdir/'endpoints.csv').open('w', newline='') as f:
        writer = None
        for path in args.data:
            metadata[path.name], rows = analyze(path)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
    (args.outdir/'models.json').write_text(json.dumps(metadata, indent=2) + '\n')
