"""
Chart-pattern detectors for the SMA150 scanner (daily closes).

Every detector looks for a bullish pattern that ends at the latest bar and reports one of:
  "setup"    - pattern is complete and price is just below the breakout line (within NEAR_PCT %)
  "breakout" - price closed above the breakout line within the last BREAKOUT_DAYS days
               and is still no more than BREAKOUT_MAX % above it

Patterns (key -> Hebrew name):
  ihs  כתף ראש כתף הפוך       at   משולש עולה        bf   דגל שורי
  db   תחתית כפולה            fw   טריז יורד         st   משולש סימטרי
  rb   תחתית מעוגלת           rect מלבן שורי         htf  דגל הדוק גבוה
"""

import numpy as np

# ============================== SETTINGS ==============================
NEAR_PCT = 5.0          # "setup": price at most this % below the breakout line
BREAKOUT_DAYS = 5       # a breakout this many days old still counts
BREAKOUT_MAX = 5.0      # % above the line - higher counts as "extended" and is dropped
LOOKBACK = 300          # bars used for pattern search
FLAT_TOL = 3.5          # % band for "horizontal" highs / lows
PRIOR_LOOK = 60         # days before a pattern used to check the prior trend
# =====================================================================

NAMES = {
    "ch": "ספל וידית", "ihs": "כתף ראש כתף הפוך", "at": "משולש עולה", "bf": "דגל שורי",
    "db": "תחתית כפולה", "fw": "טריז יורד", "st": "משולש סימטרי", "rb": "תחתית מעוגלת",
    "rect": "מלבן שורי", "htf": "דגל הדוק גבוה",
}


# ------------------------------------------------------------ helpers
def zigzag(c, thr):
    """Swing pivots on closes. A pivot is confirmed after a move of `thr` (fraction) against it.
    Returns (confirmed pivots [(i, value, 'H'|'L')], current trend +1/-1/0, index of current extreme)."""
    n = len(c)
    piv, trend, lo, hi, ext = [], 0, 0, 0, 0
    for i in range(1, n):
        v = c[i]
        if trend == 0:
            if v > c[hi]:
                hi = i
            if v < c[lo]:
                lo = i
            if hi > lo and c[hi] >= c[lo] * (1 + thr):
                piv.append((lo, c[lo], "L")); trend, ext = 1, hi
            elif lo > hi and c[lo] <= c[hi] * (1 - thr):
                piv.append((hi, c[hi], "H")); trend, ext = -1, lo
        elif trend == 1:
            if v > c[ext]:
                ext = i
            elif v <= c[ext] * (1 - thr):
                piv.append((ext, c[ext], "H")); trend, ext = -1, i
        else:
            if v < c[ext]:
                ext = i
            elif v >= c[ext] * (1 + thr):
                piv.append((ext, c[ext], "L")); trend, ext = 1, i
    return piv, trend, ext


def pivots_up_leg(c, thr):
    """Pivots ending with a low, i.e. price is in an up-leg now. If the latest low is not yet
    confirmed but price has already bounced half the threshold, it is added as a tentative low."""
    piv, trend, ext = zigzag(c, thr)
    if trend == -1 and ext < len(c) - 1 and c[-1] >= c[ext] * (1 + thr / 2):
        piv = piv + [(ext, c[ext], "L")]
    if not piv or piv[-1][2] != "L":
        return None
    return piv


def line(p1, p2):
    (i1, v1), (i2, v2) = p1, p2
    s = (v2 - v1) / (i2 - i1)
    return lambda i: v1 + s * (i - i1)


def const(v):
    return lambda i: v


def prior_up(c, i, pct):
    seg = c[max(0, i - PRIOR_LOOK):i]
    return len(seg) >= 10 and c[i] >= seg.min() * (1 + pct / 100)


def prior_down(c, i, pct):
    seg = c[max(0, i - PRIOR_LOOK):i]
    return len(seg) >= 10 and seg.max() >= c[i] * (1 + pct / 100)


def flat(vals):
    return (max(vals) - min(vals)) / max(vals) * 100 <= FLAT_TOL


def trailing_highs(piv, test, max_n=4):
    """Longest run (>=2) of the most recent highs that passes `test`."""
    hs = [p for p in piv if p[2] == "H"]
    best = None
    for m in range(2, min(max_n, len(hs)) + 1):
        if test(hs[-m:]):
            best = hs[-m:]
    return best


def lows_after(piv, i):
    return [p for p in piv if p[2] == "L" and p[0] > i]


def weeks(a, b):
    return round((b - a) / 5, 1)


# ------------------------------------------------------------ detectors
# Each detector gets closes `c` (ending at the bar being evaluated) and pivots, and returns
# {"lv": level function, "start": first bar of the pattern, "tg": target, "info": text} or None.

def det_ihs(c, piv):
    if len(piv) < 5:
        return None
    seq = piv[-5:]
    if "".join(p[2] for p in seq) != "LHLHL":
        return None
    ls, n1, hd, n2, rs = seq
    if not (hd[1] < ls[1] * 0.97 and hd[1] < rs[1] * 0.97):
        return None
    if abs(ls[1] - rs[1]) / max(ls[1], rs[1]) > 0.12:
        return None
    if not (20 <= rs[0] - ls[0] <= 220):
        return None
    if abs(n2[1] - n1[1]) / n1[1] > 0.10:
        return None
    if not prior_down(c, ls[0], 10):
        return None
    lv = line((n1[0], n1[1]), (n2[0], n2[1]))
    depth = lv(hd[0]) - hd[1]
    return {"lv": lv, "start": n1[0], "tg_add": depth,
            "info": f"ראש {round((1 - hd[1] / min(ls[1], rs[1])) * 100, 1)}% מתחת לכתפיים · {weeks(ls[0], rs[0])} שבועות"}


def det_db(c, piv):
    if len(piv) < 3:
        return None
    l1, h, l2 = piv[-3:]
    if "".join(p[2] for p in (l1, h, l2)) != "LHL":
        return None
    if abs(l1[1] - l2[1]) / min(l1[1], l2[1]) > 0.03:
        return None
    if not (20 <= l2[0] - l1[0] <= 150):
        return None
    if h[1] < max(l1[1], l2[1]) * 1.07:
        return None
    if not prior_down(c, l1[0], 12):
        return None
    low = min(l1[1], l2[1])
    return {"lv": const(h[1]), "start": h[0], "tg_add": h[1] - low,
            "info": f"שתי תחתיות בהפרש {round(abs(l1[1] - l2[1]) / low * 100, 1)}% · {weeks(l1[0], l2[0])} שבועות"}


def det_at(c, piv):
    hs = trailing_highs(piv, lambda h: flat([p[1] for p in h]))
    if not hs:
        return None
    ls = lows_after(piv, hs[0][0])
    if len(ls) < 2:
        return None
    if any(ls[k][1] < ls[k - 1][1] * 1.01 for k in range(1, len(ls))):
        return None
    if ls[-1][1] < ls[0][1] * 1.03:
        return None
    start = hs[0][0]
    if len(c) - 1 - start < 15 or not prior_up(c, start, 10):
        return None
    r = max(p[1] for p in hs)
    if r / ls[0][1] - 1 < 0.04:
        return None
    return {"lv": const(r), "start": start, "tg_add": r - ls[0][1],
            "info": f"{len(hs)} נגיעות בהתנגדות · {len(ls)} שפלים עולים · {weeks(start, len(c) - 1)} שבועות"}


def det_rect(c, piv):
    hs = trailing_highs(piv, lambda h: flat([p[1] for p in h]))
    if not hs:
        return None
    ls = lows_after(piv, hs[0][0])
    if len(ls) < 2 or not flat([p[1] for p in ls]):
        return None
    start = hs[0][0]
    if len(c) - 1 - start < 15 or not prior_up(c, start, 15):
        return None
    r, s = max(p[1] for p in hs), min(p[1] for p in ls)
    height = (np.mean([p[1] for p in hs]) / np.mean([p[1] for p in ls]) - 1) * 100
    if not (4 <= height <= 25):
        return None
    return {"lv": const(r), "start": start, "tg_add": r - s,
            "info": f"טווח {round(height, 1)}% · {len(hs)} נגיעות למעלה, {len(ls)} למטה · {weeks(start, len(c) - 1)} שבועות"}


def _desc(vals, pct):
    return all(vals[k] <= vals[k - 1] * (1 - pct / 100) for k in range(1, len(vals)))


def _asc(vals, pct):
    return all(vals[k] >= vals[k - 1] * (1 + pct / 100) for k in range(1, len(vals)))


def det_st(c, piv):
    hs = trailing_highs(piv, lambda h: _desc([p[1] for p in h], 1.5), max_n=3)
    if not hs:
        return None
    ls = lows_after(piv, hs[0][0])
    if len(ls) < 2 or not _asc([p[1] for p in ls], 1.5):
        return None
    start = hs[0][0]
    if not (15 <= len(c) - 1 - start <= 200) or not prior_up(c, start, 10):
        return None
    return {"lv": line(hs[0][:2], hs[-1][:2]), "start": start, "tg_add": hs[0][1] - ls[0][1],
            "info": f"{len(hs)} שיאים יורדים · {len(ls)} שפלים עולים · {weeks(start, len(c) - 1)} שבועות"}


def det_fw(c, piv):
    hs = trailing_highs(piv, lambda h: _desc([p[1] for p in h], 1.5), max_n=3)
    if not hs:
        return None
    ls = lows_after(piv, hs[0][0])
    if len(ls) < 2 or not _desc([p[1] for p in ls], 1.0):
        return None
    start = hs[0][0]
    if not (15 <= len(c) - 1 - start <= 200):
        return None
    su = (hs[-1][1] / hs[0][1] - 1) / (hs[-1][0] - hs[0][0])
    sl = (ls[-1][1] / ls[0][1] - 1) / (ls[-1][0] - ls[0][0])
    if not (su < sl < 0):                      # both falling, highs faster -> converging
        return None
    lv = line(hs[0][:2], hs[-1][:2])
    return {"lv": lv, "start": start, "tg_abs": hs[0][1],
            "info": f"{len(hs)} שיאים ו-{len(ls)} שפלים יורדים, מתכנסים · {weeks(start, len(c) - 1)} שבועות"}


def _flag(c, pole_days, min_gain, max_pull, max_pull_of_pole, max_flag=25, min_speed=0.0):
    e = len(c) - 1
    if e < pole_days + 30:
        return None
    w0 = e - 25
    ip = w0 + int(c[w0:e + 1].argmax())
    f = e - ip
    if not (5 <= f <= max_flag):
        return None
    peak = c[ip]
    w = c[ip - pole_days:ip + 1]
    i0 = int(w.argmin())
    base, plen = w[i0], len(w) - 1 - i0
    gain = peak / base - 1
    if gain < min_gain or plen < 3 or gain / plen < min_speed:
        return None
    flag = c[ip:e]                             # the latest bar is the one being tested against the line
    if len(flag) < 5:
        return None
    pull = peak - flag.min()
    if pull / peak > max_pull or pull > max_pull_of_pole * (peak - base):
        return None
    x = np.arange(ip, e)
    b, a = np.polyfit(x, flag, 1)
    if b / peak * 100 > 0.15:                  # flag must drift sideways or down
        return None
    top = float((flag - (a + b * x)).max())
    lv = lambda i, a=a, b=b, top=top: a + b * i + top
    return {"lv": lv, "start": ip, "tg_add": peak - base, "gain": gain, "plen": plen, "f": f,
            "pull": pull / peak}


def det_bf(c, piv):
    r = _flag(c, 20, 0.20, 0.12, 0.5, max_flag=20, min_speed=0.012)
    if not r:
        return None
    r["info"] = f"תורן +{round(r['gain'] * 100)}% ב-{r['plen']} ימים · דגל {r['f']} ימים, תיקון {round(r['pull'] * 100, 1)}%"
    return r


def det_htf(c, piv):
    r = _flag(c, 40, 0.90, 0.25, 1.0)
    if not r:
        return None
    r["info"] = f"זינוק +{round(r['gain'] * 100)}% ב-{r['plen']} ימים · דגל {r['f']} ימים, תיקון {round(r['pull'] * 100, 1)}%"
    return r


def det_rb(c, piv):
    """Rounded bottom: a U-shaped base; the breakout line is the price level where the U began."""
    e = len(c) - 1
    for i_l in range(max(0, e - 250), e - 40 + 1, 5):      # longest bowl first
        rim = c[i_l]
        if c[e] < rim * (1 - NEAR_PCT / 100):              # lip too far above the current price
            continue
        reg = c[i_l:e + 1]
        if reg[1:].max() > rim * 1.01:
            continue
        ib = int(reg.argmin())
        bottom = reg[ib]
        depth = (rim - bottom) / rim * 100
        if not (12 <= depth <= 50):
            continue
        if not (0.3 <= ib / (len(reg) - 1) <= 0.75):
            continue
        if c[e] < bottom + 0.7 * (rim - bottom):
            continue
        x = np.linspace(-1, 1, len(reg))
        coef = np.polyfit(x, reg, 2)
        if coef[0] <= 0:
            continue
        fit = np.polyval(coef, x)
        r2 = 1 - ((reg - fit) ** 2).sum() / ((reg - reg.mean()) ** 2).sum()
        if r2 < 0.8:
            continue
        return {"lv": const(rim), "start": i_l, "tg_add": rim - bottom,
                "info": f"עומק {round(depth, 1)}% · {weeks(i_l, e)} שבועות · התאמה לקשת {round(r2 * 100)}%"}
    return None


DETECTORS = {"ihs": det_ihs, "at": det_at, "bf": det_bf, "db": det_db, "fw": det_fw,
             "st": det_st, "rb": det_rb, "rect": det_rect, "htf": det_htf}


# ------------------------------------------------------------ driver
def find_patterns(close, volume=None):
    """Return a list of dicts: {k, s ('setup'|'breakout'), lv, d (% from line), tg, info}."""
    c = np.asarray(close.dropna().to_numpy(dtype=float))[-LOOKBACK:]
    n = len(c)
    if n < 120:
        return []
    rets = np.diff(c[-121:]) / c[-121:-1]
    thr = float(np.clip(3.5 * rets.std(), 0.04, 0.12))
    price = c[-1]
    found = {}
    for k in range(0, BREAKOUT_DAYS + 1):
        sub = c[:n - k] if k else c
        e = len(sub) - 1
        piv = pivots_up_leg(sub, thr)
        for key, det in DETECTORS.items():
            if key in found and (found[key]["s"] == "breakout" or k == 0):
                continue
            if det not in (det_bf, det_htf) and piv is None:
                continue
            try:
                r = det(sub, piv or [])
            except (ValueError, ZeroDivisionError, FloatingPointError):
                r = None
            if not r:
                continue
            lv = r["lv"]
            if sub[e] > lv(e):                                        # at that bar price was still below the line
                continue
            st = r["start"]
            if any(sub[i] > lv(i) * 1.03 for i in range(st + 1, e + 1)):   # no earlier escape above the line
                continue
            level = lv(n - 1)
            if level <= 0:
                continue
            d = (price / level - 1) * 100
            if k == 0:
                if not (-NEAR_PCT <= d <= 0):
                    continue
                status = "setup"
            else:
                if not (0 < d <= BREAKOUT_MAX):
                    continue
                status = "breakout"
            tg = r["tg_abs"] if "tg_abs" in r else level + r["tg_add"]
            found[key] = {"k": key, "s": status, "lv": round(float(level), 2), "d": round(float(d), 2),
                          "tg": round(float(tg), 2), "info": r["info"]}
    if "htf" in found:                 # a high tight flag is also a bull flag - keep the stronger label
        found.pop("bf", None)
    return list(found.values())


def volume_ratio(volume):
    """Last completed day's volume vs the 50-day average before it."""
    if volume is None:
        return None
    v = np.asarray(volume.dropna().to_numpy(dtype=float))
    if len(v) < 51 or v[-51:-1].mean() <= 0:
        return None
    return round(float(v[-1] / v[-51:-1].mean()), 2)
