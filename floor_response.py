"""Timing sensitivity to the feature width at fixed sampled requests.

Default: audit the saved observations offline. --run writes a new set of
observations. Copy the results directory first if retaining the original run.
"""
import argparse
import hashlib
import json
import math
import platform
import statistics as stats
from pathlib import Path

import service_extension as ext

ROOT = Path('results')
WIDTHS = (16, 64, 128)
RESULT = ROOT / 'floor_response.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paired(obs, original, n):
    data = {}
    for key in ext.ARMS:
        f, m = key
        rows = obs[f][m]['blocks']
        assert [x['block'] for x in rows] == list(range(n))
        for x, ref in zip(rows, original[f][m]['blocks']):
            for k in ('rank', 'hit1', 'hit2', 'saved_fraction', 'nested_fraction',
                      'ordered_prefix_fraction'):
                assert x[k] == ref[k], (key, x['block'], k)
            assert math.isclose(x['saved_fraction'], (x['hit1'] + x['hit2']) / 4, abs_tol=1e-15)
            assert math.isclose(x['sample_us'] + x['forward_us'], x['total_us'])
        data[key] = rows
    for i in range(n):
        assert sorted(v[i]['rank'] for v in data.values()) == list(range(4))
    delta = {}
    summary = {}
    for m in ('joint', 'separate'):
        full, half = (data[f, m] for f in ('full', 'half'))
        means = [{k: stats.mean(z[k] for z in rows) for k in
                  ('total_us', 'sample_us', 'forward_us', 'saved_fraction')}
                 for rows in (full, half)]
        a, b = means
        delta[m] = [100*(y['total_us']/x['total_us'] - 1) for x, y in zip(full, half)]
        summary[m] = dict(full=a, half=b, latency_pct=100*(b['total_us']/a['total_us']-1),
                          loss_pct=100*(1-b['saved_fraction']/a['saved_fraction']),
                          extra_calls=4*(a['saved_fraction']-b['saved_fraction']),
                          block_pct=ext.estimate(delta[m]))
    diff = [x-y for x, y in zip(delta['joint'], delta['separate'])]
    summary['joint_minus_separate_pp'] = ext.estimate(diff)
    return summary


def close(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            close(v, b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            close(x, y)
    else:
        assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--file', type=Path, default=RESULT)
    args = parser.parse_args()
    old = read(ROOT / 'service_extension.json')
    cfg = old['config']
    plans = ROOT / 'plans.json'
    assert hashlib.sha256(plans.read_bytes()).hexdigest() == cfg['plans_sha256']
    panel = {'full': read(plans), 'half': old['half_plans']}
    assert len(panel['full']) == len(panel['half']) == cfg['targets']
    if args.run:
        out = dict(python=platform.python_version(), numpy=ext.serve.np.__version__,
                   scipy=ext.serve.scipy.__version__, seed=cfg['seed'],
                   blocks=cfg['blocks'], draws_per_block_per_target=cfg['draws_per_block_per_target'],
                   plans_sha256=cfg['plans_sha256'], timings={})
        for w in WIDTHS:
            print('Timing width', w, flush=True)
            online, checks = ext.online(panel, cfg['seed'], cfg['blocks'],
                                        cfg['draws_per_block_per_target'], w)
            assert checks == cfg['warmup_checks']
            out['timings'][str(w)] = online
    else:
        out = read(args.file)
    for k in ('seed', 'blocks', 'draws_per_block_per_target', 'plans_sha256'):
        assert out[k] == cfg[k]
    assert set(out['timings']) == {str(w) for w in WIDTHS}
    summary = {}
    for name, obs in [('original', old['online']), *out['timings'].items()]:
        s = paired(obs, old['online'], cfg['blocks'])
        summary[name] = s
        print(name, 'ratio-of-means changes (%)',
              *(round(s[m]['latency_pct'], 4) for m in ('joint', 'separate')),
              'paired difference (pp)', s['joint_minus_separate_pp'])
    if args.run:
        out['summary'] = summary
        args.file.write_text(json.dumps(out, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    else:
        close(summary, out['summary'])


if __name__ == '__main__':
    main()
