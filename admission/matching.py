"""Candidate selection from feasible one bit energy costs, ordered by client ID."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(cost, k, cap, rule, seed, window):
    n, m = cost.shape
    if n < k or m * cap < k:
        return None
    if rule == "exact":
        slots = np.repeat(cost, cap, axis=1)
        a = np.concatenate((slots, np.zeros((n, n-k))), axis=1)
        try:
            rows, col = linear_sum_assignment(a)
        except ValueError:
            return None
        keep = col < cap*m
        rows, js = rows[keep], col[keep] // cap
        assert len(rows) == k
    else:
        if rule == "greedy":
            order = np.argsort(cost.min(1), kind="stable")
        elif rule == "random":
            order = np.random.default_rng(np.random.SeedSequence([seed, window, 791013])).permutation(n)
        else:
            raise ValueError(rule)
        left = np.full(m, cap)
        chosen = []
        for i in order:
            price = np.where(left > 0, cost[i], np.inf)
            j = int(np.argmin(price))
            if np.isfinite(price[j]):
                left[j] -= 1
                chosen.append((i, j))
                if len(chosen) == k:
                    break
        if len(chosen) != k:
            return None
        rows, js = np.asarray(sorted(chosen)).T
    return rows, js, float(cost[rows, js].sum())
