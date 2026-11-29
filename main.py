"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} per .in
file in MAKEFUN_INPUT_DIR (default /input) and writes one UTF-8 JSON
line {"label": ..., "onset_time": ...} per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).  Standard library only.

Method (all in log space, robust medians throughout):
  1. Drop low inactive-floor readings: the largest ratio gap in the
     sorted values below the overall median, accepted only when the
     low cluster is spread out or interleaved in time with the rest
     (so a real pre-change baseline is never mistaken for floor).
  2. Rules A/B on all active readings (glitches included): <15 active
     readings, or active span <14 days, means insufficient_data.
  3. Remove isolated single-reading glitches (deviate from both
     neighbouring medians) for shape analysis only.
  4. Bin medians smooth cycles and noise; a spike is first sought
     on raw readings (multi-day elevated run with recovery) and then
     as an elevated run of bins that later returns near the earlier
     level.  Otherwise a global model comparison on the bins decides
     step (flat then flat) vs rise (two linear segments with a slope
     jump at the breakpoint, so slow pre-onset drift does not drag
     the breakpoint early): the linear model must fit the whole post
     segment, so a ramp that flattens out still loses to the step
     model.  A change only counts as confirmed when the refined
     onset leaves >=6 readings spanning >=10 days before it and
     >=7 spanning >=14 days after it; otherwise rule C is tried.
  5. Rule C: a clear upward departure confined to the last 2-5
     elevated readings, ending <7 days after its midpoint, is
     insufficient_data (a decaying tail is a restart transient and
     a return to an earlier high level is not a new departure).
  6. Onset is refined on raw readings around the split: a
     two-segment linear breakpoint for a rise, a two-constant
     changepoint for a step, the first elevated reading for a spike.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def logv(v):
    return math.log(v) if v > 0 else -30.0


def detect_floor(ts, vs):
    """Return a boolean mask (True = inactive floor reading)."""
    n = len(vs)
    if n < 8:
        return [False] * n
    order = sorted(range(n), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    med_all = median(sv)
    best_i, best_ratio = -1, 1.0
    for i in range(n - 1):
        if sv[i + 1] > med_all or sv[i] <= 0:
            continue
        r = sv[i + 1] / sv[i]
        if r > best_ratio:
            best_ratio, best_i = r, i
    if best_i < 0 or best_ratio < 1.5:
        return [False] * n
    floor_count = best_i + 1
    if floor_count > 0.75 * n:
        return [False] * n
    floor_max = sv[best_i]
    rest = sv[floor_count:]
    if floor_max > 0.5 * median(rest):
        return [False] * n
    spread = sv[best_i] / sv[0] if sv[0] > 0 else 99.0
    # Interleaved in time?  Floor readings scattered between the
    # first and last non-floor readings, unlike a pre-change level
    # which sits entirely before the change.
    act_times = [ts[i] for i in order[floor_count:]]
    lo_t, hi_t = min(act_times), max(act_times)
    inter = sum(1 for i in order[:floor_count] if lo_t < ts[i] < hi_t)
    interleaved = inter >= max(2, 0.2 * floor_count)
    if not (interleaved or (spread >= 2.5 and best_ratio >= 2.0)):
        return [False] * n
    cut = floor_max
    return [v <= cut for v in vs]


def remove_glitches(ts, lv):
    """Drop isolated single readings far from both neighbours."""
    n = len(lv)
    keep = [True] * n
    for i in range(n):
        prev = lv[max(0, i - 5):i]
        nxt = lv[i + 1:i + 6]
        if prev and nxt:
            dp = lv[i] - median(prev)
            dn = lv[i] - median(nxt)
            if dp * dn > 0 and abs(dp) > 0.85 and abs(dn) > 0.85:
                same = False
                if i > 0 and (lv[i - 1] - median(prev)) * dp > 0 \
                        and abs(lv[i - 1] - median(prev)) > 0.6:
                    same = True
                if i + 1 < n and (lv[i + 1] - median(nxt)) * dn > 0 \
                        and abs(lv[i + 1] - median(nxt)) > 0.6:
                    same = True
                if not same:
                    keep[i] = False
        elif prev or nxt:
            side = prev if prev else nxt
            ref = median(side)
            dev = lv[i] - ref
            if abs(dev) > 1.1:
                j = i - 1 if prev else i + 1
                if 0 <= j < n and abs(lv[j] - ref) <= 0.6:
                    keep[i] = False
    return keep


def make_bins(ts, lv):
    """2-day (or span/45) bins of median log value."""
    t0, t1 = ts[0], ts[-1]
    span = max(t1 - t0, 1e-9)
    width = max(2.0, span / 45.0)
    nb = int(span / width) + 1
    buckets = [[] for _ in range(nb)]
    for t, v in zip(ts, lv):
        k = int((t - t0) / width)
        if k >= nb:
            k = nb - 1
        buckets[k].append(v)
    bins = []
    for k, b in enumerate(buckets):
        if not b:
            continue
        ct = t0 + (k + 0.5) * width
        bins.append({"t": ct, "v": median(b), "n": len(b),
                     "t0": t0 + k * width, "t1": t0 + (k + 1) * width})
    return bins


def linfit(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def compare_models(bins):
    """Best step (flat/flat) and rise (flat/linear) fits on bin values.

    Returns ((sse, split_index), ...) for step and rise, or None for
    a side with no split meeting the confirmed-change constraints.
    """
    best_step = None
    best_rise = None
    for s in range(2, len(bins) - 2):
        pre, post = bins[:s], bins[s:]
        pre_n = sum(b["n"] for b in pre)
        post_n = sum(b["n"] for b in post)
        pre_span = pre[-1]["t1"] - pre[0]["t0"]
        post_span = post[-1]["t1"] - post[0]["t0"]
        if pre_n < 6 or pre_span < 10.0:
            continue
        if post_n < 7 or post_span < 14.0:
            continue
        pm = median([b["v"] for b in pre])
        qm = median([b["v"] for b in post])
        sse_pre = sum((b["v"] - pm) ** 2 for b in pre)
        sse_step = sse_pre + sum((b["v"] - qm) ** 2 for b in post)
        if best_step is None or sse_step < best_step[0]:
            best_step = (sse_step, s)
        # Rise = two-segment linear: the slope itself must jump at
        # the breakpoint, because a slow pre-onset drift would drag
        # a flat-then-linear fit too early.
        if len(pre) >= 3 and len(post) >= 3:
            slope_pre, icept_pre = linfit([b["t"] for b in pre],
                                          [b["v"] for b in pre])
            slope, icept = linfit([b["t"] for b in post],
                                  [b["v"] for b in post])
            if slope > 0 and slope * post_span > 0.30 \
                    and slope - slope_pre > 0.01:
                sse_rise = sum(
                    (b["v"] - (icept_pre + slope_pre * b["t"])) ** 2
                    for b in pre)
                sse_rise += sum(
                    (b["v"] - (icept + slope * b["t"])) ** 2
                    for b in post)
                if best_rise is None or sse_rise < best_rise[0]:
                    best_rise = (sse_rise, s)
    return best_step, best_rise


def rise_onset_intersection(bins, s):
    """Onset of a rise as the crossing of the pre-change line and a
    quadratic fitted to the post-change bins (time-centred for
    conditioning).  A convex/concave rise starts gently, so a plain
    kink fit lands late; the crossing of the two fitted curves lands
    where the baseline first departs.  Returns None if no usable
    crossing exists.
    """
    pre, post = bins[:s], bins[s:]
    if len(pre) < 3 or len(post) < 4:
        return None
    tref = bins[s]["t"]
    slope_pre, icept_pre = linfit([b["t"] - tref for b in pre],
                                  [b["v"] for b in pre])
    xs = [b["t"] - tref for b in post]
    ys = [b["v"] for b in post]
    n = len(xs)
    sx = sum(xs)
    sx2 = sum(x * x for x in xs)
    sx3 = sum(x ** 3 for x in xs)
    sx4 = sum(x ** 4 for x in xs)
    sy = sum(ys)
    sxy = sum(x * y for x, y in zip(xs, ys))
    sx2y = sum(x * x * y for x, y in zip(xs, ys))
    mat = [[float(n), sx, sx2, sy],
           [sx, sx2, sx3, sxy],
           [sx2, sx3, sx4, sx2y]]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-12:
            return None
        mat[col], mat[piv] = mat[piv], mat[col]
        for r in range(3):
            if r != col:
                f = mat[r][col] / mat[col][col]
                for k in range(col, 4):
                    mat[r][k] -= f * mat[col][k]
    a = mat[0][3] / mat[0][0]
    b = mat[1][3] / mat[1][1]
    c = mat[2][3] / mat[2][2]
    # Pre line in centred coords: icept_pre + slope_pre * (t - tref)
    # is already centred; solve c*u^2 + (b - slope_pre)*u + (a - icept_pre) = 0.
    aq = c
    bq = b - slope_pre
    cq = a - icept_pre
    lo = bins[0]["t"]
    hi = bins[-1]["t"]
    cands = []
    if abs(aq) < 1e-12:
        if abs(bq) > 1e-12:
            cands.append(-cq / bq)
    else:
        disc = bq * bq - 4 * aq * cq
        if disc >= 0:
            root = math.sqrt(disc)
            cands.append((-bq - root) / (2 * aq))
            cands.append((-bq + root) / (2 * aq))
    best = None
    for u in cands:
        t = tref + u
        if lo <= t <= hi and (best is None or abs(t - tref) < abs(best - tref)):
            best = t
    return best


def spike_reading_level(c_t, c_lv):
    """Spike scan on raw readings, for long series whose bins are too
    coarse to resolve a multi-day spike.  A run needs >=3 readings
    spanning >=2.5 days and a real recovery afterwards, so a brief
    restart transient (a few readings over ~1 day) never qualifies.
    """
    n = len(c_t)
    if n < 15:
        return None
    span = c_t[-1] - c_t[0]
    early = [v for t, v in zip(c_t, c_lv) if t < c_t[0] + 0.25 * span]
    base = median(early) if early else median(c_lv)
    i = 0
    while i < n:
        if c_lv[i] < base + 0.30:
            i += 1
            continue
        j = i
        while j + 1 < n and c_lv[j + 1] >= base + 0.25:
            j += 1
        if len(range(i, j + 1)) >= 3 and c_t[j] - c_t[i] >= 2.5:
            run_med = median([c_lv[k] for k in range(i, j + 1)])
            pre = [k for k in range(i) if c_t[k] >= c_t[i] - 30.0]
            after = [c_lv[k] for k in range(j + 1, min(n, j + 6))]
            if run_med >= base + 0.35 and len(pre) >= 6 \
                    and c_t[pre[-1]] - c_t[pre[0]] >= 10.0 \
                    and after and median(after) <= base + 0.30:
                return 0.5 * (c_t[i - 1] + c_t[i]) if i > 0 else None
        i = j + 1
    return None


def classify(ts, vs):
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    floor = detect_floor(ts, vs)
    act_t = [t for t, f in zip(ts, floor) if not f]
    act_v = [v for v, f in zip(vs, floor) if not f]
    # Rules A / B use all active readings, glitches included.
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    act_lv = [logv(v) for v in act_v]
    keep = remove_glitches(act_t, act_lv)
    c_t = [t for t, k in zip(act_t, keep) if k]
    c_lv = [v for v, k in zip(act_lv, keep) if k]
    if len(c_t) < 15:
        c_t, c_lv = act_t, act_lv
    bins = make_bins(c_t, c_lv)
    if len(bins) < 4:
        return "no_change", None
    span = c_t[-1] - c_t[0]
    early = [b["v"] for b in bins if b["t"] < c_t[0] + 0.2 * span]
    base_early = median(early) if early else median([b["v"] for b in bins[:3]])

    # --- spike on raw readings first (long series, coarse bins) ---
    rl = spike_reading_level(c_t, c_lv)
    if rl is not None:
        return "spike_recovery", round(rl, 4)

    # --- spike: an elevated run of bins that later recovers ---
    spike = None
    for s in range(len(bins)):
        pre = bins[:s]
        if len(pre) < 2:
            continue
        base = median([b["v"] for b in pre])
        if bins[s]["v"] < base + 0.30:
            continue
        e = s
        while e < len(bins) and bins[e]["v"] >= base + 0.25:
            e += 1
        run = bins[s:e]
        run_n = sum(b["n"] for b in run)
        run_span = run[-1]["t1"] - run[0]["t0"]
        # A real spike spans several days and several bins; a single
        # bin of high readings is a restart transient or a glitch.
        run_ts = [t for t in c_t if run[0]["t0"] <= t < run[-1]["t1"]]
        read_span = (run_ts[-1] - run_ts[0]) if len(run_ts) >= 2 else 0.0
        rest = bins[e:]
        if run_n >= 3 and run_span >= 2.0 and len(run) >= 2 \
                and read_span >= 2.0 and rest:
            late = median([b["v"] for b in rest[-2:]])
            if late <= base + 0.30:
                first_t = None
                for t, v in zip(c_t, c_lv):
                    if t >= run[0]["t0"]:
                        first_t = t
                        break
                prev_t = None
                for t in c_t:
                    if first_t is not None and t < first_t:
                        prev_t = t
                if first_t is not None and prev_t is not None:
                    spike = (0.5 * (prev_t + first_t), base)
                    break
    if spike is not None:
        return "spike_recovery", round(spike[0], 4)

    # --- change gate: late level vs early level, or best split ---
    late = [b["v"] for b in bins if b["t"] > c_t[-1] - 0.2 * span]
    late_level = median(late) if late else bins[-1]["v"]
    best_sep = None
    for s in range(1, len(bins)):
        pre, post = bins[:s], bins[s:]
        pre_n = sum(b["n"] for b in pre)
        post_n = sum(b["n"] for b in post)
        pre_span = pre[-1]["t1"] - pre[0]["t0"]
        post_span = post[-1]["t1"] - post[0]["t0"]
        if pre_n < 6 or pre_span < 10.0:
            continue
        if post_n < 7 or post_span < 14.0:
            continue
        sep = median([b["v"] for b in post]) - median([b["v"] for b in pre])
        if best_sep is None or sep > best_sep:
            best_sep = sep
    if (late_level - base_early) >= 0.18 or \
            (best_sep is not None and best_sep >= 0.18):
        # Global model comparison on the bins: a step is flat then
        # flat, a rise is flat then linear.  The linear model must
        # fit the whole post segment, so a ramp that flattens out
        # still loses to the step model.
        step_fit, rise_fit = compare_models(bins)
        if step_fit is not None:
            half_w = max(35.0, 1.5 * max(2.0, span / 45.0))
            label = None
            onset = None
            if rise_fit is not None and rise_fit[0] < 0.75 * step_fit[0]:
                label = "sustained_rise"
                onset = rise_onset_intersection(bins, rise_fit[1])
                if onset is None:
                    onset = refine_onset(c_t, c_lv,
                                         bins[rise_fit[1]]["t0"], True,
                                         half_w)
            else:
                label = "step_stable"
                onset = refine_onset(c_t, c_lv, bins[step_fit[1]]["t0"],
                                     False, half_w)
            # A confirmed change needs >=6 readings strictly before
            # onset spanning >=10 days and >=7 at/after onset
            # spanning >=14 days (all active readings, glitches
            # included).  A late tail that fails this is not a
            # confirmed change: fall through to rule C.
            if onset is not None:
                pre_a = [t for t in act_t if t < onset]
                post_a = [t for t in act_t if t >= onset]
                if len(pre_a) >= 6 and len(post_a) >= 7 \
                        and pre_a[-1] - pre_a[0] >= 10.0 \
                        and post_a[-1] - post_a[0] >= 14.0:
                    return label, round(onset, 4)

    # --- rule C: departure only in the last 2-5 elevated readings ---
    tail = rule_c_tail(c_t, c_lv, act_t)
    if tail is not None:
        return "insufficient_data", None
    return "no_change", None


def refine_onset(ts, lv, approx, is_rise, half_width=35.0):
    """Changepoint on raw readings near approx (a bin start time).

    Readings within half_width days of approx are fitted (subsampled
    to at most 400 points), so the cost stays bounded even for very
    long or dense series.
    """
    win = [(t, v) for t, v in zip(ts, lv) if abs(t - approx) <= half_width]
    if len(win) < 6:
        win = list(zip(ts, lv))
    if len(win) > 400:
        step = (len(win) + 399) // 400
        win = win[::step]
    wts = [w[0] for w in win]
    wlv = [w[1] for w in win]
    if is_rise:
        best = None
        for k in range(3, len(wts) - 2):
            pre_t, pre_v = wts[:k], wlv[:k]
            post_t, post_v = wts[k:], wlv[k:]
            slope_pre, icept_pre = linfit(pre_t, pre_v)
            slope, icept = linfit(post_t, post_v)
            if slope <= slope_pre:
                continue
            sse = sum((v - (icept_pre + slope_pre * t)) ** 2
                      for t, v in zip(pre_t, pre_v))
            sse += sum((v - (icept + slope * t)) ** 2
                       for t, v in zip(post_t, post_v))
            onset = 0.5 * (wts[k - 1] + wts[k])
            if best is None or sse < best[0]:
                best = (sse, onset)
        if best is not None:
            return best[1]
    best = None
    best_k = None
    for k in range(3, len(wts) - 2):
        pre, post = wlv[:k], wlv[k:]
        pm, qm = median(pre), median(post)
        sse = sum((v - pm) ** 2 for v in pre)
        sse += sum((v - qm) ** 2 for v in post)
        if best is None or sse < best[0]:
            best = (sse, 0.5 * (wts[k - 1] + wts[k]))
            best_k = k
    if best is None:
        return None
    # A finite ramp starts earlier than its two-constant midpoint.
    # Only walk back when the transition itself spans >2 days (an
    # abrupt step keeps the changepoint midpoint, which is exact).
    pm, qm = median(wlv[:best_k]), median(wlv[best_k:])
    sep = qm - pm
    if sep <= 0:
        return best[1]
    lo_thr = pm + 0.10
    j0 = None
    for jj in range(best_k - 1, -1, -1):
        if wlv[jj] <= lo_thr:
            j0 = jj
            break
    i1 = None
    for ii in range(best_k, len(wts)):
        if wlv[ii] >= qm - 0.10:
            i1 = ii
            break
    if j0 is None or i1 is None or wts[i1] - wts[j0] <= 2.0:
        return best[1]
    hi_thr = pm + 0.5 * sep
    for i in range(1, len(wts)):
        if wlv[i] < hi_thr:
            continue
        nxt = wlv[i:i + 5]
        if nxt and median(nxt) < hi_thr:
            continue
        j = None
        for jj in range(i - 1, -1, -1):
            if wlv[jj] <= lo_thr:
                j = jj
                break
        if j is not None:
            return 0.5 * (wts[j] + wts[i])
    return best[1]


def rule_c_tail(c_t, c_lv, act_t):
    """Return the tail if rule C fires, else None."""
    n = len(c_t)
    if n < 3:
        return None
    tail = []
    i = n - 1
    while i >= 0:
        before = c_lv[max(0, i - 12):i]
        if not before:
            break
        ref = median(before)
        if c_lv[i] >= ref + 0.25:
            tail.append(i)
            i -= 1
        else:
            break
    tail.reverse()
    if not (2 <= len(tail) <= 5):
        return None
    # A decaying tail is a restart transient, not a departure.
    if c_lv[tail[-1]] < c_lv[tail[0]] - 0.30:
        return None
    # A return to an earlier high level is not a new departure.
    half = c_lv[:max(1, n // 2)]
    if abs(median(half) - median([c_lv[j] for j in tail])) <= 0.20:
        return None
    t_first = c_t[tail[0]]
    t_pre = None
    for t in act_t:
        if t < t_first:
            t_pre = t
    if t_pre is None:
        return None
    mid = 0.5 * (t_pre + t_first)
    if act_t[-1] - mid < 7.0:
        return tail
    return None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "insufficient_data", None
    if label not in LABELS:
        label = "no_change"
    if label in ("no_change", "insufficient_data"):
        onset = None
    if onset is not None:
        onset = max(ts[0], min(ts[-1], float(onset)))
    line = json.dumps({"label": label, "onset_time": onset},
                      separators=(",", ":"))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
