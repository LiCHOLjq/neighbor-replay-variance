"""Check the subset-sum reduction and solve both examples on labeled orders.

Run with Python 3, NumPy and SciPy. The only output is a JSON report on stdout.
"""

import json
from fractions import Fraction
from itertools import combinations, permutations, product

import numpy as np
from scipy.optimize import linprog


def require(condition, details):
    if not condition:
        raise AssertionError(details)


def reduction_scores(weights, target):
    h = 1 + target + sum(weights)
    q = [h * 5**i for i in range(1, len(weights) + 1)]
    base = [0] * (len(weights) - 1)
    for value, increment in zip(q, weights):
        base.extend((value, value + increment))
    base.append(sum(q) + target)
    scale = 1 << len(base)
    common = [2 * scale * v + (1 << j) for j, v in enumerate(base)]
    return [common[:-1] + [common[-1] + sign * scale] for sign in (-1, 1)]


def check_reduction():
    """Exhaust a small integer grid, including repetitions and impossible targets."""
    checked = feasible = infeasible = rank_sets = 0
    for m in range(2, 5):
        subsets = list(combinations(range(3 * m), m))
        for weights in product(range(1, 4), repeat=m):
            answers = {
                sum(x for x, take in zip(weights, mask) if take)
                for mask in product((False, True), repeat=m)
            }
            for target in range(1, sum(weights) + 2):
                case = (weights, target)
                old, new = reduction_scores(weights, target)
                orders = []
                for scores in (old, new):
                    require(len(set(scores)) == len(scores), ("item tie", case))
                    ordered = sorted(scores)
                    sums = [sum(ordered[i] for i in s) for s in subsets]
                    require(len(set(sums)) == len(sums), ("subset tie", case))
                    orders.append(sorted(range(len(sums)), key=sums.__getitem__))
                inverted = orders[0] != orders[1]
                require(inverted == (target in answers), ("wrong order", case))
                checked += 1
                feasible += int(inverted)
                infeasible += int(not inverted)
                rank_sets += len(subsets)
    return {
        "instances": checked,
        "solvable": feasible,
        "unsolvable": infeasible,
        "rank_sets_per_side": rank_sets,
        "grid": "m=2..4, all ordered weights in 1..3, target=1..sum(weights)+1",
    }


def check_example(old, new, scores, floors, minima, weight_pairs, gap):
    """Use one transport variable per pair of full labeled permutations."""
    left = list(permutations(old))
    right = list(permutations(new))
    size = len(left)
    require(size == len(right), "equal degrees required")
    mu = (sum(scores[i] for i in new) - sum(scores[i] for i in old)) / len(old)
    variables = size**2
    margins = np.zeros((2 * size, variables))
    costs = np.empty((2, variables))
    replay = np.empty((2, variables))
    for col, (a, b) in enumerate(product(left, right)):
        margins[col // size, col] = margins[size + col % size, col] = 1
        for j, k in enumerate((1, 2)):
            change = sum(scores[b[t]] - scores[a[t]] for t in range(k)) / k
            costs[j, col] = (change - mu) ** 2
            replay[j, col] = set(a[:k]) == set(b[:k])

    rhs = np.full(2 * size, 1 / size)
    worst_error = 0.0
    solves = 0

    def verify(objective, active, expected):
        nonlocal solves, worst_error
        requested = np.array([float(floors[i]) for i in active])
        events = replay[active]
        result = linprog(
            objective, A_ub=-events, b_ub=-requested,
            A_eq=margins, b_eq=rhs, bounds=(0, None), method="highs",
        )
        require(result.success, result.message)
        x = result.x
        error = max(
            abs(float(objective @ x) - float(expected)),
            float(np.max(np.abs(margins @ x - rhs))),
            float(np.max(requested - events @ x)),
            float(-np.min(x)),
        )
        require(error < 1e-9, (old, new, expected, result.fun, error))
        worst_error = max(worst_error, error)
        solves += 1

    # Each separate LP sees only its own replay floor.
    for j in (0, 1):
        verify(costs[j], [j], minima[j])
    checked = []
    for u, v in weight_pairs:
        excess = gap(u, v)
        expected = u * minima[0] + v * minima[1] + excess
        verify(u * costs[0] + v * costs[1], [0, 1], expected)
        checked.append({"weights": [u, v], "joint": str(expected), "gap": str(excess)})
    return {
        "permutations_per_side": size,
        "variables_per_lp": variables,
        "lp_checks": solves,
        "separate": [str(x) for x in minima],
        "joint_checks": checked,
        "max_error": worst_error,
    }


def main():
    reduction = check_reduction()
    three = check_example(
        ("x", "u", "v"), ("u", "v", "y"), {"x": 0, "u": 0, "v": 1, "y": 2},
        (Fraction(1, 3), Fraction(1, 3)), (Fraction(2, 9), Fraction(2, 9)),
        [(1, 1)], lambda u, v: Fraction(u, 3),
    )
    four = check_example(
        ("u", "x", "v", "w"), ("u", "v", "y", "w"),
        {"u": 0, "x": 1, "v": 2, "y": 3, "w": 4},
        (0, 0), (Fraction(1, 4), 0),
        [(1, 1), (1, 7), (1, 8), (1, 9), (1, 16), (3, 2)],
        lambda u, v: min(Fraction(2 * u, 3), Fraction(v, 12)),
    )
    print(json.dumps({
        "reduction": reduction,
        "three_items": three,
        "four_items": four,
        "total_lp_checks": three["lp_checks"] + four["lp_checks"],
    }, indent=2))


if __name__ == "__main__":
    main()
