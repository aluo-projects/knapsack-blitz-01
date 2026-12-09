"""Exact 0/1 knapsack solver (Python 3.13, standard library only).

Reads one test batch from /input/<id>.in (the only file in /input) and
writes one answer per case to /output/<id>.out.  Falls back to standard
input / standard output when no /input file is present (local testing).

Every case is solved exactly.  Per case the cheapest exact method is
chosen from the case's own sizes only (never from wall-clock time, so
runs are deterministic):

  * all usable items fit  -> their total value;
  * DP over capacities    -> when n * W is small;
  * DP over values        -> when n * total value is small;
  * meet in the middle    -> when few usable items remain;
  * Pareto frontier       -> safety net for anything else.

The two DPs use C-speed list operations (list comprehensions plus
map(max/min)) instead of Python-level inner loops.
"""

import os
import sys
from bisect import bisect_right


def dp_capacity(items, W):
    """Max value with capacity W.  dp[c] = best value with weight <= c."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[w:] = max(dp[w:], [x + v for x in dp[:W + 1 - w]])
        shifted = [x + v for x in dp[:W + 1 - w]]
        dp[w:] = map(max, dp[w:], shifted)
    return dp[W]


def dp_value(items, W, total_value):
    """Max value with capacity W.  dp[v] = min weight reaching value v."""
    big = 10 ** 30
    dp = [big] * (total_value + 1)
    dp[0] = 0
    for w, v in items:
        shifted = [x + w for x in dp[:total_value + 1 - v]]
        dp[v:] = map(min, dp[v:], shifted)
    # Largest v with dp[v] <= W, found with a C-speed reverse search.
    ok = bytes([d <= W for d in dp])
    return ok.rfind(1)


def meet_in_middle(items, W):
    """Exact solver for few items: split in half, enumerate, prune, search."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(cw + w, cv + v) for cw, cv in res if cw + w <= W]
        return res

    a = subsets(left)
    b = subsets(right)
    b.sort()
    bw = []
    bv = []
    best = -1
    for w, v in b:
        if v > best:
            best = v
            bw.append(w)
            bv.append(v)
    ans = 0
    for w, v in a:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            tot = v + bv[i]
            if tot > ans:
                ans = tot
    return ans


def pareto_frontier(items, W):
    """Exact solver via the list of non-dominated (weight, value) pairs.

    Both lists stay sorted by weight with strictly increasing values, so
    each item merges them in one linear pass.
    """
    fr = [(0, 0)]
    for w, v in items:
        cand = [(cw + w, cv + v) for cw, cv in fr if cw + w <= W]
        if not cand:
            continue
        kept = []
        best = -1
        i = 0
        j = 0
        nf = len(fr)
        nc = len(cand)
        while i < nf or j < nc:
            if j >= nc or (i < nf and (fr[i][0] < cand[j][0]
                                       or (fr[i][0] == cand[j][0]
                                           and fr[i][1] >= cand[j][1]))):
                cw, cv = fr[i]
                i += 1
            else:
                cw, cv = cand[j]
                j += 1
            if cv > best:
                best = cv
                kept.append((cw, cv))
        fr = kept
    return fr[-1][1]


def solve_case(items, W):
    """Max total value of a subset of items with total weight at most W."""
    free = 0
    usable = []
    for w, v in items:
        if w > W:
            continue
        if w == 0:
            free += v
        elif v:
            usable.append((w, v))
    if not usable:
        return free
    total_weight = 0
    total_value = 0
    for w, v in usable:
        total_weight += w
        total_value += v
    if total_weight <= W:
        return free + total_value
    n = len(usable)
    cap_cost = n * W
    val_cost = n * total_value
    cap_ok = cap_cost <= 2000000
    val_ok = val_cost <= 2000000
    if cap_ok and (not val_ok or cap_cost <= val_cost):
        return free + dp_capacity(usable, W)
    if val_ok:
        return free + dp_value(usable, W, total_value)
    if n <= 32:
        return free + meet_in_middle(usable, W)
    return free + pareto_frontier(usable, W)


def solve_all(data):
    """Parse one batch (T, then per case N W and N weight/value lines)."""
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        for _ in range(n):
            items.append((nums[idx], nums[idx + 1]))
            idx += 2
        out.append(solve_case(items, W))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    answers = solve_all(data)
    text = "\n".join(str(a) for a in answers) + "\n"
    if names:
        os.makedirs(out_dir, exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
