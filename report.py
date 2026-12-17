"""Recompute manuscript summaries from the supplied observations, without downloading data."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean, median, stdev

import numpy as np
from scipy.stats import t

P = Path(__file__).resolve().parent / "results"
GRAPHS = ("CollegeMsg", "Email-Eu", "MathOverflow")
FLOORS = ((0, 0), (.5, .5), (1, 0), (0, 1), (1, 1))


def read(name):
    return json.loads((P / (name + ".json")).read_text(encoding="utf-8-sig"))


def table(name):
    with (P / (name + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-9):
    if not math.isclose(float(a), float(b), abs_tol=tol, rel_tol=tol):
        raise ValueError(f"Mismatch: {a} vs {b}")


def key(row):
    return row["graph"], int(row["node"])


def mean(rows, field):
    return fmean(float(r[field]) for r in rows)


def interval(values):
    m = fmean(values)
    half = t.ppf(.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
    return m - half, m + half


def frontiers():
    blocks = defaultdict(list)
    seen = set()
    for row in table("frontiers"):
        k1, k2, a, b, c = map(int, (row[k] for k in ("k1", "k2", "a", "b", "c")))
        floor = float(row["r1"]), float(row["r2"])
        group = row["direction"], row["score"], k1, k2, floor
        idx = key(row), group
        assert idx not in seen and floor in FLOORS and k1 < k2 <= c <= min(a, b)
        seen.add(idx)
        assert int(row["ordered_cells"]) == math.perm(a, k2) * math.perm(b, k2)
        assert 0 < int(row["cells"]) <= int(row["ordered_cells"])
        close(float(row["first"]) + float(row["second"]), row["sep"])
        close(float(row["joint"]) - float(row["sep"]), row["gap"])
        if .5 in floor:
            assert not int(row["certified"]) and not row["exact_gap"]
            assert float(row["gap"]) >= -1e-7
            strict = float(row["gap"]) > 1e-8
        else:
            gap = Fraction(row["exact_gap"])
            assert int(row["certified"]) and gap >= 0
            close(float(gap), row["gap"])
            strict = gap > 0
        assert int(row["strict"]) == strict
        row["degree"] = max(a, b)
        blocks[group].append(row)
    assert len(seen) == 7585 and len(blocks) == 25
    for group in blocks:
        assert {key(r) for r in blocks[group]} == {key(r) for r in blocks[group[:-1]+((1, 1),)]}

    def primary(ratios):
        return blocks["in", "log", 1, 2, ratios]

    full = primary((1, 1))
    lookup = {key(r): r for r in full}
    projection = {key(r): r for r in table("projection")}
    controls = {key(r): r for r in table("controls")}
    assert controls.keys() == lookup.keys()
    for k, r in controls.items():
        close(r["independent"], Fraction(r["ind1"]) + Fraction(r["ind2"]))
        close(r["priority"], Fraction(r["prio1"]) + Fraction(r["prio2"]))
        item = lookup[k]
        assert int(r["brute"]) == (int(item["a"]) + int(item["b"]) - int(item["c"]) <= 6)
    assert len(full) == len(lookup) == 1198 and lookup.keys() == projection.keys()
    for k, r in projection.items():
        close(r["joint"], lookup[k]["joint"])
        w = float(Fraction(r["exact"]))
        close(w, r["projection"])
        assert w + 1e-9 >= float(r["joint"])
        assert int(r["strict"]) == (w > float(r["joint"]) + 1e-9)
        assert int(r["brute"]) == (lookup[k]["degree"] <= 5)

    def line(label, rows, injection=False):
        separate, joint = mean(rows, "sep"), mean(rows, "joint")
        excess = 100 * mean(rows, "gap") / separate
        count = sum(int(r["strict"]) for r in rows)
        extra = ""
        if injection:
            for source, field in ((projection, "projection"), (controls, "independent"), (controls, "priority")):
                extra += f' {mean([source[key(r)] for r in rows], field):10.6f}'
        print(f"{label:21} {len(rows):4d} {count:4d} {separate:10.6f} {joint:10.6f} {excess:6.3f}{extra}")

    print("Group                    n  gap   separate      joint excess%  injection independent   priority")
    for graph in GRAPHS:
        line(graph, [r for r in full if r["graph"] == graph], True)
    line("All", full, True)
    for ratios in FLOORS:
        line(str(ratios), primary(ratios))
    for equal in (False, True):
        line("Equal" if equal else "Unequal", [r for r in full if (r["a"] == r["b"]) == equal])
    for lo, hi in ((2, 10), (11, 30), (31, 100), (101, math.inf)):
        line(f"Degree {lo}-{hi}", [r for r in full if lo <= r["degree"] <= hi])
    line("Log degree <= 12", [r for r in full if r["degree"] <= 12])
    line("Cap degree <= 12", blocks["in", "cap", 1, 2, (1, 1)])
    line("Log (2,4)", blocks["in", "log", 2, 4, (1, 1)])
    for score in ("log", "cap"):
        rows = blocks["out", score, 1, 2, (1, 1)]
        line("Outgoing " + score, rows)
    print("Joint reduction vs injection (%)", round(100*(1-mean(full, "joint")/mean(projection.values(), "projection")), 4))
    print("Injection strict, brute", *(sum(int(r[x]) for r in projection.values()) for x in ("strict", "brute")))
    print("Priority brute", sum(int(r["brute"]) for r in controls.values()))
    print("Joint increase from zero to full (%)", round(100*(mean(full, "joint")/mean(primary((0, 0)), "joint")-1), 4))
    print("Median cells, raw cells, histogram ms, LP ms",
          *(round(median(float(r[x]) for r in full), 5) for x in ("cells", "ordered_cells", "hist_ms", "lp_ms")))
    print("Median raw/compressed", round(median(int(r["ordered_cells"])/int(r["cells"]) for r in full), 5))
    big = max(full, key=lambda r: int(r["ordered_cells"]))
    print("Largest raw case", key(big), big["a"], big["b"], big["ordered_cells"], big["cells"])
    return lookup


def service(lookup):
    plans = read("plans")
    service = read("service")
    two = read("twolayer")
    digest = hashlib.sha256((P / "plans.json").read_bytes()).hexdigest()
    assert digest == service["config"]["plans_sha256"] == two["config"]["plans_sha256"]
    targets = {(p["dataset"], p["node"]) for p in plans}
    assert len(targets) == len(plans) == 48
    for g in GRAPHS:
        pool = [u for (h, u), r in lookup.items() if g == h and r["degree"] <= 16]
        chosen = sorted(pool, key=lambda u: hashlib.sha256(f"913|{g}|{u}".encode()).digest())[:16]
        assert {(g, u) for u in chosen} <= targets
    stats = {s["method"]: s for s in service["summary"]}
    print("\nService      hit1%   hit2%   nested% sample_us total_us  index_B   peak_B output_MAE")
    for method, blocks in service["blocks"].items():
        s = stats[method]
        assert len(blocks) == 16
        for x in ("hit1", "hit2", "nested_fraction", "sample_us", "total_us"):
            close(s[x], mean(blocks, x))
        rows = [r for r in service["requests"] if r["method"] == method]
        assert len(rows) == 192
        close(s["output_mae"], fmean(abs(r["output_mean"]-r["output_reference"]) for r in rows))
        if method in ("separate", "joint"):
            for k in (1, 2):
                close(s["expected_hit"+str(k)], fmean(
                    math.comb(int(lookup[i]["c"]), k)/math.comb(lookup[i]["degree"], k) for i in targets))
        print(f'{method:12} {100*s["hit1"]:6.2f} {100*s["hit2"]:7.2f} {100*s["nested_fraction"]:9.2f}'
              f' {s["sample_us"]:9.3f} {s["total_us"]:8.3f} {s["index_traced_bytes"]:8d}'
              f' {s["peak_traced_bytes"]:8d} {s["output_mae"]:10.6f}')
    print("Expected ceiling hit rates (%)", *(round(100*stats["joint"][k], 4) for k in ("expected_hit1", "expected_hit2")))
    for comp in service["paired"]:
        name = comp["contrast"].split()[-1]
        diff = [a["total_us"]-b["total_us"] for a, b in zip(service["blocks"]["joint"], service["blocks"][name])]
        ci = interval(diff)
        for x, y in zip(ci, comp["total_us_ci95"]):
            close(x, y)
        print(comp["contrast"], "pointwise 95% CI (us)", *(round(x, 4) for x in ci))
    build = math.fsum(p["joint_ms"] for p in plans)
    joint, priority = stats["joint"], stats["priority"]
    print("Plan ms, joint index ms, priority index ms", *(round(x, 4) for x in (build, joint["init_ms"], priority["init_ms"])))
    saving = priority["total_us"]-joint["total_us"]
    if saving > 0:
        threshold = 1000*(build + joint["init_ms"]-priority["init_ms"])/saving
        print("Approx. break-even draws vs priority, total and per target", round(threshold), round(threshold/len(plans)))
    else:
        print("No online saving vs priority in this run")
    return two


def inference(two):
    counts = Counter(r["panel"] for r in two["panel"])
    assert counts == two["counts"] == {"same": 29, "different": 8, "excluded": 11}
    assert len(two["requests"]) == 296 and len(two["changes"]) == 116
    assert all(r["separate_tv"] == 0 and 0 <= r["merged_tv"] <= r["exposure"] for r in two["requests"])
    print("\nTwo layers, same downstream root. All 296 separate TV distances are zero.")
    print("Role fanouts   changed/n   merged_TV  exposure  lower/tied/higher  independent  paired")
    for s in two["summary"]:
        if s["panel"] != "same":
            continue
        def selected(r):
            return all(s[k] == r[k] for k in ("panel", "role", "fanouts"))
        rows = list(filter(selected, two["requests"]))
        changes = list(filter(selected, two["changes"]))
        assert len(rows) == 58 and len(changes) == 29
        count = sum(r["merged_changed"] for r in rows)
        d = Counter(r["variance_direction"] for r in changes)
        assert (count, d[-1], d[1]) == (s["merged_changed"], s["improved"], s["worsened"])
        for r in changes:
            close(r["paired_variance"], r["independent_variance"] - 2*r["covariance"])
        print(f'{s["role"]:4} {str(s["fanouts"]):8} {count:4}/58 {mean(rows, "merged_tv"):11.6f}'
              f' {mean(rows, "exposure"):9.6f} {d[-1]:6}/{d[0]}/{d[1]:<6}'
              f' {mean(changes, "independent_variance"):12.6f} {mean(changes, "paired_variance"):9.6f}')


def pilots():
    motif = read("motif")
    print("\nMotif [1, 2], seeds, disjoint, ones, zeros")
    for r in motif["rows"]:
        assert r["ones"]+r["zeros"] == motif["draws_per_cell"]
        if r["fanout"] == [1, 2]:
            print(r["seeds"], r["disjoint"], r["ones"], r["zeros"])
    with np.load(P / "native_flags.npz", allow_pickle=False) as f:
        flags = f["native"].astype(float)
        assert len(set(f["roots"])) == 12 and flags.shape == (2, 2, 12, 4096, 2)
        assert np.isin(flags, [0, 1]).all()
    print("Cora merged minus singleton in percentage points, pointwise 95% block intervals")
    for i, schedule in enumerate(("[8, 2]", "[2, 8]")):
        for j, policy in enumerate(("uniform", "enriched")):
            delta = flags[i, j, ..., 1] - flags[i, j, ..., 0]
            values = delta.reshape(12, 32, 128).mean(axis=(0, 2)) * 100
            print(schedule, policy, *(round(x, 4) for x in (fmean(values), *interval(values))))


def added_checks():
    from weights import summarize
    from service_extension import diagnostics
    from revision_audit import archived_cora, service_panel, two_layer_summary
    print("\nDemand at the ceilings")
    summarize()
    weights=read("weight_checks")
    assert weights["independent_labeled_programs"]==212
    assert max(weights["max_absolute_error_unnormalized"], weights["max_constraint_violation"]) < 1e-8
    print(weights)
    datasets=read('revision_audit')
    a=datasets['networks']
    print("Network   raw  non-loop  incoming-both  changed  selected  mean ceilings (%)")
    for g,x in a['funnel'].items():
        q=a['graph'][g]
        print(g,*[x[k] for k in ('all_vertices','nonloop_vertices','incoming_both','changed','selected')],
              round(q['ceiling1_pct'],4),round(q['ceiling2_pct'],4))
    print("Structural tests",a['theorem4']['all'])
    print("Costs",a['prices'])
    print("Equal degree vs all, relative percentage",a['degree_split']['equal_excess_vs_pooled_pct'])
    print("Injection vs priorities",a['vs_priority'])
    print("Joint variance greater than priority",a['joint_above_priority'])
    print("Support/bound",a['realized_over_bound']['side_width']['sides'])
    print("Matrix/bound",a['realized_over_bound']['side_width']['matrix'])
    for r,s in zip(archived_cora(),datasets['cora']):
        close(r['mean_pp'],s['mean_pp'])
        for x,y in zip(r['t95_pp'],s['t95_pp']):close(x,y)
    for x,y in zip(two_layer_summary(read("twolayer"))['results'],datasets['prediction']['results']):
        for k in ('independent','paired','sign_p','tv_over_exposure','pct_change_in_means'):close(x[k],y[k])
        print('Prediction',x['role'],x['fanouts'],'change in means (%)',round(x['pct_change_in_means'],5),
              'TV/exposure',round(x['tv_over_exposure'],5),'fair-sign reference',x['sign_p'])
    cases=datasets['root_u']['cases']
    assert len(cases)==58
    for row in cases:
        assert row['output_worse']==(Fraction(row['hidden_cov'])<0)
        assert row['local_improved']==(Fraction(row['local_cov'])>0)
    print('Negative output covariance / positive local covariance among them',
          sum(x['output_worse'] for x in cases),sum(x['output_worse'] and x['local_improved'] for x in cases))
    panel=read('plans')
    costs=service_panel(panel)
    print("Method    removed (%)   nested (%)   setup ms")
    for k,row in costs['rows'].items():
        print(k,*[round(row[j],5) for j in ['observed_removed_pct','nested_pct','setup_ms']])
    print("Ceiling (%), priority gain captured (%)",costs['removed_ceiling_pct'],
          costs['rows']['priority']['expected_headroom_capture_pct'])
    print("Joint minus Separate",json.dumps(costs['joint_minus_other']['separate']))
    ext=read('service_extension')
    assert ext['config']['plans_sha256']==hashlib.sha256((P/'plans.json').read_bytes()).hexdigest()
    diag=diagnostics(panel)
    assert diag['exact']==ext['nesting']['exact']
    assert diag['cells_total']==ext['nesting']['cells_total']
    print("Both nested, independent-side product",diag['full_separate_nesting'],diag['product_of_side_probabilities'])
    print("Token-path cells",diag['cells_total'])
    trials=ext['setup']['repeat_total_ms']
    assert len(trials)==12
    for key in ['joint','separate']:
        close(median(x[key] for x in trials),ext['setup']['repeat_median_ms'][key])
    print('Median construction ms',ext['setup']['repeat_median_ms'])
    for floor,arm in ext['online'].items():
        for k in ['sample_us','total_us','hit1','hit2']:
            changes=[x[k]-y[k] for x,y in zip(arm['joint']['blocks'],arm['separate']['blocks'])]
            assert len(changes)==16
            ref=arm['joint_minus_separate'][k]
            close(fmean(changes),ref['mean'])
            for x,y in zip(interval(changes),ref['ci95']):close(x,y)
        print(floor,'paired joint minus separate us',arm['joint_minus_separate']['total_us'])
    print("New summaries checked against stored data. Input-level counts require revision_audit.py.")


def demand_and_service_checks():
    import demand
    import floor_response as response

    print("\nDemand, common floors and timing sensitivity")
    raw = demand.panel()
    stored = read("demand")
    groups = stored["single_plan"]
    values = [v for _, _, v in raw]
    pooled = demand.demand(values)
    def compare(rows, table):
        computed = demand.single_plan(rows)
        for name, v in computed.items():
            if v is None:
                assert table[name] is None
            else:
                close(v, table[name])
        print("size, conflicts, penalty (%)", len(rows), computed["strict"],
              round(float(computed["penalty_pct"]), 6))
    compare(values, groups["pooled"])
    for graph in demand.GRAPHS:
        compare([v for g, _, v in raw if g == graph], groups["by_network"][graph])
    for label, _ in demand.BANDS:
        compare([v for _, b, v in raw if b == label], groups["by_larger_degree"][label])
    for label, rows in [("pooled", values)] + [
            (g, [v for graph, _, v in raw if graph == g]) for g in demand.GRAPHS]:
        ref = stored["demand"]["pooled"] if label == "pooled" else stored["demand"]["by_network"][label]
        comp = demand.demand(rows)
        for new, old in zip(comp["settings"], ref["settings"]):
            for name in ("separate", "joint", "gap", "excess_pct"):
                close(new[name], old[name])
        print(label, "excess (%)", [round(float(z["excess_pct"]), 6) for z in comp["settings"]])
    l, m, h = [v["gap"] for v in pooled["settings"]]
    penalty = m - (l + h) / 2
    assert penalty == demand.single_plan(values)["gap"] and penalty >= 0
    print("Pooled absolute penalty per request", float(penalty))

    data = read("length_effect")
    v, s = data["vertices"], data["summary"]
    ids = {key(x) for x in v}
    assert ids == {key(x) for x in table("weights")} and len(v) == len(ids) == 1198
    F = Fraction
    for x in v:
        assert 0 < F(x["p2"]) < F(x["p1"])
        assert F(x["zero"][0]) <= F(x["common_p2"][0]) <= F(x["own"][0])
        assert F(x["zero"][1]) <= F(x["common_p2"][1]) == F(x["own"][1])
    assert sum(F(x["common_p2"][0]) < F(x["own"][0]) for x in v) == s["vertices_strict_common_to_own"]
    for name in ("independent", "fixed_injection", "zero", "common_p2", "own"):
        a, b = [sum(F(x[name][k]) for x in v)/len(v) for k in (0, 1)]
        ref = s["pairs"][name]
        for k, z in zip(("mean1", "mean2", "ratio", "difference"), (a, b, a/b, a-b)):
            close(z, ref[k])
        print(name, "mean1, mean2, ratio", *[round(float(z), 7) for z in (a, b, a/b)])
    assert (a, b) == (pooled["V1"], pooled["V2"])
    print("Strict singleton changes under own vs common floors", s["vertices_strict_common_to_own"])

    old = read("service_extension")
    widths = read("floor_response")
    assert widths["plans_sha256"] == old["config"]["plans_sha256"] == hashlib.sha256(
        (P/"plans.json").read_bytes()).hexdigest()
    for k, obs in [("original", old["online"]), *widths["timings"].items()]:
        summary = response.paired(obs, old["online"], old["config"]["blocks"])
        response.close(summary, widths["summary"][k])
        print(k, "Joint and Separate time increases (%)",
              *[round(summary[m]["latency_pct"], 5) for m in ("joint", "separate")],
              "paired difference (pp)", summary["joint_minus_separate_pp"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this audit")
    inference(service(frontiers()))
    pilots()
    th, val = read("theory"), read("validation")
    raw = val["raw_labeled_lp"]
    assert val["passed"] and max(raw["max_abs_error"].values()) <= val["absolute_tolerance"]
    assert raw["max_constraint_violation"] <= val["absolute_tolerance"]
    print("\nIndependent checks from the stored diagnostics")
    print("Reduction grid, example LPs", th["reduction"]["instances"], th["total_lp_checks"])
    print("Sorted endpoints, raw LPs", val["sorted_single_endpoints"]["distinct_values"], raw["lp_solves"])
    print("Raw max joint error, max constraint violation", raw["max_abs_error"]["joint"], raw["max_constraint_violation"])
    added_checks()
    demand_and_service_checks()
    print("All summary checks passed.")
