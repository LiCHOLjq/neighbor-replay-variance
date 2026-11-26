"""Linux CPU benchmark for exact endpoint compilation over independent anchor nodes."""

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import platform
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter

from experiment import load_snapshots
from histograms import ENCODINGS, endpoints, get_hist


FANOUTS = (2, 4, 8)
FIELDS = ('support_old', 'support_new', 'common_batches', 'old_scores', 'new_scores',
          'common_id_scores', 'mass_den', 'max_copy_num', 'free_copy_num',
          'min_var_num', 'endpoint_var_num', 'var_den')
SHARDS = 128
GRAPH_DATA = {}
TASKS = [[] for _ in range(SHARDS)]


def shard_id(name, node):
    token = f'{name}|{node}'.encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], 'big') % SHARDS


def prepare_graphs(files, seed):
    info = {}
    for path in files:
        if path.name in GRAPH_DATA:
            raise ValueError(f'Duplicate input filename: {path.name}')
        snapshots, meta = load_snapshots(path, seed)
        _, old, new = next(s for s in snapshots if s[0] == 'temporal_halves')
        neighbors = {v for g in (old, new) for row in g.values() for v in row}
        degrees = {v: len(old.get(v, ())) for v in neighbors}
        features = {'log2_floor': {v: (d + 1).bit_length() - 1 for v, d in degrees.items()},
                    'cap31': {v: min(d, 31) for v, d in degrees.items()}}
        GRAPH_DATA[path.name] = (old, new, features)
        eligible = sorted(n for n in old.keys() & new.keys()
                          if min(len(old[n]), len(new[n])) >= min(FANOUTS))
        for node in eligible:
            TASKS[shard_id(path.name, node)].append((path.name, node))
        info[path.name] = dict(eligible_nodes=len(eligible), median_time=meta['median_timestamp'],
                               input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return info


def shard_digest(rows):
    digest = hashlib.sha256()
    for row in sorted(rows):
        digest.update(json.dumps(row, ensure_ascii=True, separators=(',', ':')).encode())
        digest.update(b'\n')
    return len(rows), digest.digest()


def whole_digest(shards):
    digest = hashlib.sha256()
    count = 0
    for length, chunk in shards:
        count += length
        digest.update(length.to_bytes(8, 'big'))
        digest.update(chunk)
    return count, digest.hexdigest()


def reference_digest(path):
    rows = [[] for _ in range(SHARDS)]
    seen = set()
    with path.open(encoding='utf-8', newline='') as handle:
        for record in csv.DictReader(handle):
            key = (record['dataset'], record['encoding'], int(record['node']), int(record['k']))
            if key in seen:
                raise ValueError(f'Duplicate reference key: {key}')
            seen.add(key)
            rows[shard_id(key[0], key[2])].append(key + tuple(int(record[f]) for f in FIELDS))
    return whole_digest([shard_digest(part) for part in rows])


def compile_shard(index):
    rows = []
    for name, node in TASKS[index]:
        old, new, features = GRAPH_DATA[name]
        a, b = old[node], new[node]
        sizes = [k for k in FANOUTS if k <= min(len(a), len(b))]
        for enc in ENCODINGS:
            hists = get_hist(a, b, features[enc], sizes)
            for k in sizes:
                ha, hb, hc = (h[k] for h in hists)
                result = endpoints(ha, hb, hc, k)
                rows.append((name, enc, node, k) + tuple(result[f] for f in FIELDS))
    return shard_digest(rows)


def run_once(workers, reference):
    started = perf_counter()
    if workers == 1:
        partial = [compile_shard(i) for i in range(SHARDS)]
    else:
        context = multiprocessing.get_context('fork')
        pool = context.Pool(processes=workers)
        try:
            partial = pool.map(compile_shard, range(SHARDS), chunksize=1)
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
    count, digest = whole_digest(partial)
    if (count, digest) != reference:
        raise ArithmeticError(f'Endpoint reference mismatch: {count}, {digest}')
    return dict(workers=workers, seconds=perf_counter() - started, endpoints=count,
                endpoint_digest=digest)


def environment():
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    quota = {}
    for name in ('/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
                 '/sys/fs/cgroup/cpu/cpu.cfs_period_us'):
        path = Path(name)
        if path.is_file():
            quota[name] = path.read_text().strip()
    model = None
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                model = line.partition(':')[2].strip()
                break
    return dict(platform=platform.platform(), python=sys.version, cpu_model=model,
                cpu_count=os.cpu_count(), sched_affinity=affinity, cgroup_cpu_quota=quota)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, nargs='+', required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--blocks', type=int, default=5)
    args = p.parse_args()
    workers = sorted(set(args.workers))
    if min(workers) < 1 or 1 not in workers or args.blocks < 1:
        p.error('Positive workers and block count, including the serial baseline, are required.')
    if max(workers) > 1 and 'fork' not in multiprocessing.get_all_start_methods():
        p.error('Parallel runs require fork. Use Linux, or --workers 1 for a serial check.')
    data = prepare_graphs(args.data, args.seed)
    reference = reference_digest(args.reference)
    rng = random.Random(args.seed)
    orders = [rng.sample(workers, len(workers)) for _ in range(args.blocks)]
    metadata = dict(data=data, environment=environment(), seed=args.seed, blocks=args.blocks,
                    workers=workers, order=orders, fanouts=FANOUTS, encodings=ENCODINGS,
                    integer_fields_hashed=FIELDS, reference_digest=reference[1],
                    reference_rows=reference[0], reference_file_sha256=hashlib.sha256(
                        args.reference.read_bytes()).hexdigest(), shards=SHARDS, pool_chunksize=1,
                    method='Process count 1 uses the same compile_shard function serially. '
                    'Other counts fork after graph preparation. Each run creates and joins its '
                    'own pool. 128 hash-partitioned anchor shards are fixed across all runs; '
                    'chunk size one. No explicit CPU pinning. No warmup. Timed region includes '
                    'all integer histograms, endpoint compilation, serialization for digests, '
                    'worker startup/teardown, IPC and reference digest comparison. Graph I/O, '
                    'snapshot assembly, frozen feature encoding, work partitioning and reference '
                    'CSV ingestion occur outside timing. Sampling, training and inference are '
                    'outside the benchmark.', runs=[])
    for i, order in enumerate(orders, 1):
        block = []
        for j, w in enumerate(order, 1):
            row = dict(block=i, position=j, **run_once(w, reference))
            block.append(row)
            print(f"block={i} workers={w} seconds={row['seconds']:.4f} verified", flush=True)
        baseline = next(row['seconds'] for row in block if row['workers'] == 1)
        for row in block:
            row['paired_speedup'] = baseline / row['seconds']
        metadata['runs'].extend(block)
    meta_summary = {}
    for w in workers:
        selected = [r for r in metadata['runs'] if r['workers'] == w]
        ratios = [r['paired_speedup'] for r in selected]
        meta_summary[w] = dict(median_sec=statistics.median(r['seconds'] for r in selected),
                               median_paired_speedup=statistics.median(ratios),
                               min_paired_speedup=min(ratios), max_paired_speedup=max(ratios))
    metadata['summary'] = meta_summary
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
