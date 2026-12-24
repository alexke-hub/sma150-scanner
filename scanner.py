"""
SMA 150 Pullback Scanner  ->  docs/index.html (GitHub Pages)

Scans all US stocks (NYSE / Nasdaq / AMEX) with price > $10 and market cap > $1B,
and keeps those trading close to a flat-or-rising 150-day simple moving average.

Settings are in the CONFIG block below.
"""

import datetime as dt
import html
import json
import math
import os
import sys
import time
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

import patterns as PT
from yfinance import EquityQuery as Q

# ============================== CONFIG ==============================
MIN_PRICE = 10.0          # $
MIN_MCAP = 1_000_000_000  # $
SMA_LEN = 150
MIN_DIST = -2.0           # % distance of price from SMA150 (lower bound)
MAX_DIST = 7.0            # % distance of price from SMA150 (upper bound)
SLOPE_DAYS = 20           # trading days used to measure SMA slope
MIN_SLOPE = 0.0           # % change of SMA150 over SLOPE_DAYS (0 = flat or rising)
EXCHANGES = ["NMS", "NGM", "NCM", "NYQ", "ASE"]

MAX_SPREAD = 2.0          # % - an extended-hours price counts only if bid/ask spread is at most this
                          #     (filters lone trades in thin pre-market, e.g. BSY +7.6% on one print)
USE_PREMARKET = True      # use today's latest price (pre-market or regular session) as today's bar

# ---- Cup & Handle (ספל וידית) - detected on daily closes ----
CH_ENABLED = True
CUP_MIN_DAYS = 35         # cup length: 7 weeks minimum
CUP_MAX_DAYS = 200        # cup length: ~40 weeks maximum
CUP_MIN_DEPTH = 12.0      # % drop from left rim to cup bottom
CUP_MAX_DEPTH = 40.0
RIGHT_RIM_MIN = 90.0      # right rim must reach at least this % of the left rim
HANDLE_MIN_DAYS = 5
HANDLE_MAX_DAYS = 25
HANDLE_MAX_DEPTH = 15.0   # % pullback in the handle
PRIOR_UPTREND = 20.0      # % rise into the left rim (within the 120 days before it)
BREAKOUT_DAYS = 5         # a breakout this many days old still counts
BREAKOUT_MAX = 5.0        # % above the pivot - higher counts as "extended" and is dropped
PATTERNS_ENABLED = True   # the other chart patterns - settings are in patterns.py
# ====================================================================

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
UNIVERSE_CACHE = os.path.join(OUT_DIR, "universe.csv")
RESULTS_CSV = os.path.join(OUT_DIR, "results.csv")
HISTORY_DIR = os.path.join(OUT_DIR, "history")


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------ universe
def get_universe() -> pd.DataFrame:
    query = Q("and", [
        Q("gt", ["intradaymarketcap", MIN_MCAP]),
        Q("gt", ["intradayprice", MIN_PRICE]),
        Q("eq", ["region", "us"]),
        Q("is-in", ["exchange", *EXCHANGES]),
    ])
    rows, offset, size, total = [], 0, 250, None
    while total is None or offset < total:
        res = None
        for attempt in range(4):
            try:
                res = yf.screen(query, offset=offset, size=size,
                                sortField="intradaymarketcap", sortAsc=False)
                break
            except Exception as e:
                log(f"  screen retry {attempt + 1}: {e}")
                time.sleep(5 * (attempt + 1))
        if res is None:
            raise RuntimeError("Yahoo screener unavailable")
        quotes = res.get("quotes", [])
        total = res.get("total", 0)
        if not quotes:
            break
        for q in quotes:
            if q.get("quoteType") != "EQUITY":
                continue
            rows.append({
                "Ticker": q.get("symbol"),
                "Name": q.get("shortName") or q.get("longName") or "",
                "Exchange": q.get("fullExchangeName") or q.get("exchange") or "",
                "MarketCap_B": round((q.get("marketCap") or 0) / 1e9, 2),
            })
        offset += size
    df = pd.DataFrame(rows).drop_duplicates("Ticker")
    log(f"  universe: {len(df)} stocks")
    return df


def load_universe() -> pd.DataFrame:
    # the list of stocks changes slowly - fetch it once a day, reuse it in later runs the same day
    today = str(dt.datetime.now(ZoneInfo("America/New_York")).date())
    stamp = os.path.join(OUT_DIR, "universe_date.txt")
    if os.path.exists(UNIVERSE_CACHE) and os.path.exists(stamp) and open(stamp).read().strip() == today:
        uni = pd.read_csv(UNIVERSE_CACHE)
        log(f"  universe: {len(uni)} stocks (cached today)")
        return uni
    try:
        uni = get_universe()
        if len(uni) > 200:
            uni.to_csv(UNIVERSE_CACHE, index=False)
            with open(stamp, "w") as fh:
                fh.write(today)
            return uni
        raise RuntimeError("universe too small")
    except Exception as e:
        log(f"  universe fetch failed ({e}); using cached list")
        if os.path.exists(UNIVERSE_CACHE):
            return pd.read_csv(UNIVERSE_CACHE)
        raise


# ------------------------------------------------------------ prices
VOLUMES = {}   # ticker -> daily volume series (filled by download_closes)


def download_closes(tickers, chunk=100):
    out = {}
    today = dt.datetime.now(ZoneInfo("America/New_York")).date()
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                data = yf.download(batch, period="2y", interval="1d", auto_adjust=True,
                                   group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:
                log(f"  download retry {attempt + 1}: {e}")
                time.sleep(5)
                data = None
        if data is None or data.empty:
            continue
        for t in batch:
            try:
                s = data[t]["Close"] if len(batch) > 1 else data["Close"]
                if isinstance(s, pd.DataFrame):
                    s = s.iloc[:, 0]
                out[t] = s
                v = data[t]["Volume"] if len(batch) > 1 else data["Volume"]
                if isinstance(v, pd.DataFrame):
                    v = v.iloc[:, 0]
                v = v.dropna()
                VOLUMES[t] = v[v.index.date < today]          # completed days only
            except KeyError:
                pass
        log(f"  prices: {min(i + chunk, len(tickers))} / {len(tickers)}")
    return out


def yahoo_quotes(tickers, chunk=150):
    """Live quotes from Yahoo (the numbers its website shows), in batches.
    Returns {ticker: (price, volume, prev_close, time_ny)} for stocks that traded today
    (pre-market, regular session or after-hours). prev_close = official close of the last session."""
    from concurrent.futures import ThreadPoolExecutor
    from yfinance.data import YfData
    ny = ZoneInfo("America/New_York")
    today = dt.datetime.now(ny).date()
    yfd = YfData()
    fields = ("symbol,regularMarketPrice,regularMarketTime,regularMarketPreviousClose,regularMarketVolume,"
              "preMarketPrice,preMarketTime,postMarketPrice,postMarketTime,bid,ask")

    def one(batch):
        for attempt in range(2):
            try:
                j = yfd.get_raw_json("https://query1.finance.yahoo.com/v7/finance/quote",
                                     params={"symbols": ",".join(batch), "fields": fields})
                return (j.get("quoteResponse") or {}).get("result") or []
            except Exception as e:
                err = e
                time.sleep(2)
        log(f"  quote batch failed: {err}")
        return []

    t2d = lambda ts: dt.datetime.fromtimestamp(ts, ny) if ts else None
    out = {}
    batches = [tickers[i:i + chunk] for i in range(0, len(tickers), chunk)]
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(one, batches):
            for q in res:
                t = q.get("symbol")
                rt, rp = t2d(q.get("regularMarketTime")), q.get("regularMarketPrice")
                if not t or not rt or not rp:
                    continue
                cand, vol = [], 0
                if rt.date() == today:
                    prev = q.get("regularMarketPreviousClose")
                    cand.append((rt, rp, True))
                    vol = q.get("regularMarketVolume") or 0
                else:
                    prev = rp                      # regular session not started yet: last price = last close
                for k in ("preMarket", "postMarket"):
                    pt, pp = t2d(q.get(k + "Time")), q.get(k + "Price")
                    if pt and pp and pt.date() == today:
                        cand.append((pt, pp, False))
                if not (cand and prev):
                    continue
                ts, price, regular = max(cand, key=lambda x: x[0])
                if not regular:
                    # outside regular hours trades are thin: require a tight bid/ask around the price
                    bid, ask = q.get("bid") or 0, q.get("ask") or 0
                    if bid > 0 and ask > 0:
                        spread = (ask - bid) / ((ask + bid) / 2) * 100
                        if spread > MAX_SPREAD or not (bid * 0.995 <= price <= ask * 1.005):
                            continue
                out[t] = (float(price), float(vol), float(prev), ts)
    return out


def apply_premarket(closes, chunk=100):
    """Add today's latest trade (pre-market or regular session, New York time) as today's bar.
    Returns (closes, {ticker: (price, prev_close)}, latest_time_str)."""
    ny = ZoneInfo("America/New_York")
    now = dt.datetime.now(ny)
    today = now.date()
    pm, latest, yday = {}, None, {}
    tickers = list(closes)
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        try:
            data = yf.download(batch, period="2d", interval="5m", prepost=True, auto_adjust=True,
                               group_by="ticker", threads=True, progress=False)
        except Exception as e:
            log(f"  live-price batch failed: {e}")
            continue
        if data is None or data.empty:
            continue
        idx = data.index
        idx = idx.tz_convert(ny) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(ny)
        mins = idx.hour * 60 + idx.minute
        mask = (idx.date == today) & (mins < 16 * 60)
        ymask = (idx.date < today) & (mins >= 9 * 60 + 30) & (mins < 16 * 60)   # last regular session
        for t in batch:
            try:
                s = data[t]["Close"] if len(batch) > 1 else data["Close"]
            except KeyError:
                continue
            ys = pd.Series(s.to_numpy(), index=idx)[ymask].dropna()
            if len(ys):
                yday[t] = (ys.index[-1].date(), float(ys.iloc[-1]))
            s = pd.Series(s.to_numpy(), index=idx)[mask].dropna()
            if s.empty:
                continue
            pm[t] = float(s.iloc[-1])
            ts = s.index[-1]
            latest = ts if latest is None or ts > latest else latest
        log(f"  live prices: {min(i + chunk, len(tickers))} / {len(tickers)} ({len(pm)} traded)")
    try:
        qs = yahoo_quotes(tickers)
    except Exception as e:
        log(f"  quotes failed: {e}")
        qs = {}
    if qs:
        for t, (price, vol, prev, ts) in qs.items():
            pm[t] = price
            latest = ts if latest is None or ts > latest else latest
        log(f"  live quotes: {len(qs)} stocks traded today")
    out, info, added = {}, {}, 0
    for t, c in closes.items():
        c = c.dropna()
        if len(c) and c.index[-1].date() >= today:      # drop a partial bar for today, if Yahoo sent one
            c = c[c.index.date < today]
        if t in yday and len(c) and c.index[-1].date() < yday[t][0]:
            # Yahoo's daily bars sometimes lag a day - add the last session's close from 5-minute bars
            ts_y = pd.Timestamp(yday[t][0])
            if getattr(c.index, "tz", None) is not None:
                ts_y = ts_y.tz_localize(c.index.tz)
            c = pd.concat([c, pd.Series([yday[t][1]], index=[ts_y])])
            added += 1
        if t in pm and len(c):
            info[t] = (pm[t], float(c.iloc[-1]))
            ts_today = pd.Timestamp(today)
            if getattr(c.index, "tz", None) is not None:
                ts_today = ts_today.tz_localize(c.index.tz)
            c = pd.concat([c, pd.Series([pm[t]], index=[ts_today])])
        out[t] = c
    if added:
        log(f"  last session added from 5-minute bars for {added} stocks (daily bars were behind)")
    return out, info, (latest.strftime("%H:%M") if latest is not None else None)


# ------------------------------------------------------------ analysis
def analyze(close: pd.Series):
    close = close.dropna()
    if len(close) < SMA_LEN + SLOPE_DAYS:
        return None
    sma = close.rolling(SMA_LEN).mean()
    price, sma_now, sma_then = float(close.iloc[-1]), float(sma.iloc[-1]), float(sma.iloc[-1 - SLOPE_DAYS])
    if not (sma_now > 0 and sma_then > 0) or math.isnan(sma_now):
        return None
    return {
        "Price": round(price, 2),
        "SMA150": round(sma_now, 2),
        "Dist_%": round((price / sma_now - 1) * 100, 2),
        "Slope_%": round((sma_now / sma_then - 1) * 100, 2),
        "Above_20d": int((close.iloc[-20:] > sma.iloc[-20:]).sum()),
        "Last_Date": str(close.index[-1].date()),
    }


def _find_cup_handle(c):
    """Look for a cup with a handle that is still forming at the end of `c` (numpy array of closes).
    Returns dict or None."""
    n = len(c)
    win = HANDLE_MAX_DAYS + 1
    if n < CUP_MIN_DAYS + win:
        return None
    # right rim = highest close of the last few weeks; everything after it is the handle
    i_r = n - win + int(c[n - win:].argmax())
    h_len = n - 1 - i_r
    if h_len < HANDLE_MIN_DAYS:
        return None
    rim_r = c[i_r]
    h_low = c[i_r:].min()
    h_depth = (rim_r - h_low) / rim_r * 100
    if h_depth > HANDLE_MAX_DEPTH or h_depth < 1.0:
        return None
    # left rim: walk back from the nearest candidate to the farthest
    lo = max(0, i_r - CUP_MAX_DAYS)
    for i_l in range(i_r - CUP_MIN_DAYS, lo - 1, -1):
        rim_l = c[i_l]
        if rim_l < c[max(0, i_l - 5):i_l + 6].max():          # must be a local peak
            continue
        if c[i_l + 1:i_r].max() > rim_l:                      # nothing inside the cup above the left rim
            continue
        if not (RIGHT_RIM_MIN / 100 * rim_l <= rim_r <= 1.05 * rim_l):
            continue
        cup = c[i_l:i_r + 1]
        i_b = int(cup.argmin())
        bottom = cup[i_b]
        depth = (rim_l - bottom) / rim_l * 100
        if not (CUP_MIN_DEPTH <= depth <= CUP_MAX_DEPTH):
            continue
        if not (0.2 <= i_b / (len(cup) - 1) <= 0.8):           # rounded, not V at an edge
            continue
        if h_low < bottom + 0.5 * (rim_l - bottom):           # handle in the upper half of the cup
            continue
        if h_depth > 0.5 * depth + 1:                          # handle shallower than the cup
            continue
        pre = c[max(0, i_l - 120):i_l]
        if len(pre) < 20 or rim_l < pre.min() * (1 + PRIOR_UPTREND / 100):
            continue
        return {"pivot": float(rim_r), "depth": depth, "weeks": (i_r - i_l) / 5,
                "h_depth": h_depth, "h_days": h_len}
    return None


def cup_handle(close: pd.Series):
    """'handle' = handle still forming (price below pivot); 'breakout' = closed above pivot recently."""
    c = close.dropna().to_numpy(dtype=float)
    if len(c) < 120:
        return None
    price = c[-1]
    for k in range(0, BREAKOUT_DAYS + 1):
        p = _find_cup_handle(c[:len(c) - k] if k else c)
        if not p:
            continue
        dist = (price / p["pivot"] - 1) * 100
        if k == 0 and price <= p["pivot"]:
            status = "handle"
        elif k > 0 and 0 < dist <= BREAKOUT_MAX:
            status = "breakout"
        else:
            continue
        return {"CH": status, "CH_Pivot": round(p["pivot"], 2), "CH_PivotDist_%": round(dist, 2),
                "CH_Depth_%": round(p["depth"], 1), "CH_Weeks": round(p["weeks"], 1),
                "CH_Handle_%": round(p["h_depth"], 1)}
    return None


def scan(uni, closes, pm_info=None):
    pm_info = pm_info or {}
    rows = []
    for t, s in closes.items():
        m = analyze(s)
        if not m or m["Price"] < MIN_PRICE:
            continue
        sma_ok = MIN_DIST <= m["Dist_%"] <= MAX_DIST and m["Slope_%"] >= MIN_SLOPE
        ch = cup_handle(s) if CH_ENABLED else None
        pats = []
        if ch:
            pats.append({"k": "ch", "s": "setup" if ch["CH"] == "handle" else "breakout",
                         "lv": ch["CH_Pivot"], "d": ch["CH_PivotDist_%"],
                         "tg": round(ch["CH_Pivot"] * (1 + ch["CH_Depth_%"] / 100), 2),
                         "info": f"ספל {ch['CH_Weeks']} שבועות בעומק {ch['CH_Depth_%']}% · ידית {ch['CH_Handle_%']}%"})
        if PATTERNS_ENABLED:
            try:
                pats += PT.find_patterns(s)
            except Exception as e:
                log(f"  patterns failed for {t}: {e}")
        if sma_ok or pats:
            pm = {}
            if t in pm_info:
                pm = {"PM": True, "PM_Chg_%": round((pm_info[t][0] / pm_info[t][1] - 1) * 100, 2)}
            rows.append({"Ticker": t, **m, "SMA_OK": sma_ok, **(ch or {}), **pm,
                         "PT": json.dumps(pats, ensure_ascii=False), "VR": PT.volume_ratio(VOLUMES.get(t))})
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res = res.merge(uni, on="Ticker", how="left")
    return res.sort_values("Dist_%", key=lambda s: s.abs()).reset_index(drop=True)


# ------------------------------------------------------------ html
def tv_symbol(t):
    return t.replace("-", ".")


def nz(v, default=None):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    return v if isinstance(v, str) else float(v)


def build_html(res: pd.DataFrame, prev: set, n_universe: int, n_priced: int,
               pm_time=None, n_pm=0) -> str:
    now = dt.datetime.now(ZoneInfo("Asia/Jerusalem"))
    data_date = res["Last_Date"].max() if not res.empty else "-"
    ltr = lambda x: f'<bdi dir="ltr">{x}</bdi>'
    records = []
    for _, r in res.iterrows():
        records.append({
            "t": r["Ticker"], "n": str(r.get("Name", "") or ""), "p": r["Price"],
            "s": r["SMA150"], "d": r["Dist_%"], "sl": r["Slope_%"], "a": int(r["Above_20d"]),
            "m": float(r.get("MarketCap_B", 0) or 0), "x": str(r.get("Exchange", "") or ""),
            "new": r["Ticker"] not in prev, "tv": tv_symbol(r["Ticker"]),
            "ok": bool(r.get("SMA_OK", True)), "ch": nz(r.get("CH"), ""),
            "cp": nz(r.get("CH_Pivot")), "cpd": nz(r.get("CH_PivotDist_%")), "cdp": nz(r.get("CH_Depth_%")),
            "cw": nz(r.get("CH_Weeks")), "chd": nz(r.get("CH_Handle_%")),
            "pm": nz(r.get("PM_Chg_%")) if nz(r.get("PM"), False) else None,
            "pt": json.loads(r["PT"]) if isinstance(r.get("PT"), str) else [],
            "vr": nz(r.get("VR")),
        })
    if pm_time:
        price_note = (f"מחירים עדכניים עד {ltr(pm_time)} שעון ניו יורק ל-{n_pm:,} מניות שנסחרו היום; "
                      f"לשאר - מחיר הסגירה האחרון")
    else:
        price_note = f"מחירים: סגירה של {html.escape(str(data_date))} (אין עדיין מסחר היום)"
    n_ch = sum(1 for r in records if r["pt"])
    pnames = json.dumps(PT.NAMES, ensure_ascii=False)
    pat_opts = "".join(f'<option value="{k}">{html.escape(v)}</option>' for k, v in PT.NAMES.items())
    n_sma = sum(1 for r in records if r["ok"])
    payload = json.dumps(records, ensure_ascii=False)
    repo = os.environ.get("GITHUB_REPOSITORY", "alexke-hub/sma150-scanner")
    params = (f"מחיר מעל {ltr(f'${MIN_PRICE:g}')} · שווי שוק מעל {ltr(f'${MIN_MCAP/1e9:g}B')} · "
              f"מרחק מ-SMA{SMA_LEN}: בין {ltr(f'{MIN_DIST:g}%')} ל-{ltr(f'+{MAX_DIST:g}%')} · "
              f"שיפוע SMA ב-{SLOPE_DAYS} ימים: לפחות {ltr(f'{MIN_SLOPE:g}%')}<br>"
              f"ספל וידית: ספל של {CUP_MIN_DAYS // 5}-{CUP_MAX_DAYS // 5} שבועות בעומק {ltr(f'{CUP_MIN_DEPTH:g}%')} עד {ltr(f'{CUP_MAX_DEPTH:g}%')} · "
              f"ידית של {HANDLE_MIN_DAYS}-{HANDLE_MAX_DAYS} ימים בירידה של עד {ltr(f'{HANDLE_MAX_DEPTH:g}%')} · "
              f"\"פריצה\" = סגירה מעל נקודת הפריצה ב-{BREAKOUT_DAYS} הימים האחרונים (עד {ltr(f'+{BREAKOUT_MAX:g}%')})<br>"
              f"תבניות גרף: \"לפני פריצה\" = התבנית הושלמה והמחיר עד {ltr(f'{PT.NEAR_PCT:g}%')} מתחת לקו הפריצה · "
              f"\"פריצה\" = סגירה מעל הקו ב-{PT.BREAKOUT_DAYS} הימים האחרונים (עד {ltr(f'+{PT.BREAKOUT_MAX:g}%')}) · זיהוי לפי מחירי סגירה יומיים")
    return f"""<!DOCTYPE html>
<html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>סורק SMA150</title>
<style>
:root{{--bg:#0f1115;--card:#171a21;--line:#262b36;--txt:#e6e8ee;--mut:#8b93a5;--acc:#4f8cff;--up:#22c55e;--dn:#ef4444}}
*{{box-sizing:border-box}}body{{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--txt)}}
.wrap{{max-width:1150px;margin:0 auto;padding:24px 16px}}
h1{{margin:0 0 4px;font-size:24px}}.sub{{color:var(--mut);font-size:13px;margin-bottom:16px;line-height:1.6}}
.stats{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}}
.stat b{{display:block;font-size:22px}}.stat span{{color:var(--mut);font-size:12px}}
.bar{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;align-items:center}}
input,select{{background:var(--card);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:14px}}
label{{color:var(--mut);font-size:13px;display:flex;gap:6px;align-items:center}}
.tbl{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}
th{{position:sticky;top:0;background:#1c2029;color:var(--mut);font-weight:600;cursor:pointer;user-select:none}}
th:hover{{color:var(--txt)}}tr:hover td{{background:#1d222c}}
td.num{{font-variant-numeric:tabular-nums;direction:ltr;text-align:left}}
a{{color:var(--acc);text-decoration:none;font-weight:600}}
.name{{color:var(--mut);max-width:240px;overflow:hidden;text-overflow:ellipsis}}
.badge{{background:#1e3a8a;color:#bfdbfe;border-radius:6px;padding:1px 6px;font-size:11px;margin-inline-start:6px}}
.pos{{color:var(--up)}}.neg{{color:var(--dn)}}.empty{{padding:30px;text-align:center;color:var(--mut)}}
.wrap{{max-width:1600px}}
.layout{{display:grid;grid-template-columns:minmax(0,1fr) 440px;gap:16px;align-items:start}}
.side{{position:sticky;top:12px;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.side-h{{display:flex;justify-content:space-between;align-items:center;padding:10px 12px;border-bottom:1px solid var(--line);font-size:14px;gap:8px}}
.side-h .nm{{color:var(--mut);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
#chart{{height:420px}}.side .hint{{height:420px;display:flex;align-items:center;justify-content:center;color:var(--mut);font-size:14px;padding:20px;text-align:center}}
.btn{{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:8px 14px;font-size:14px;cursor:pointer;font-weight:600}}
.btn:hover{{filter:brightness(1.1)}}
.cnt{{color:var(--mut);font-size:13px;margin-inline-start:auto}}
tbody tr{{cursor:pointer}}tr.sel td{{background:#22324f!important}}
.ch{{border-radius:6px;padding:1px 7px;font-size:12px;margin-inline-end:6px}}.ch.handle{{background:#422006;color:#fde68a}}.ch.breakout{{background:#14532d;color:#bbf7d0}}
.ch.setup{{background:#422006;color:#fde68a}}td.pts{{white-space:normal;min-width:150px;max-width:300px}}.pt{{white-space:nowrap;display:inline-block;margin:1px 0}}
.pinfo{{padding:8px 12px;border-bottom:1px solid var(--line);font-size:13px;line-height:1.7;max-height:150px;overflow-y:auto}}.pinfo .pi{{color:var(--mut);font-size:12px}}
.ext{{font-size:12px;margin-inline-start:6px;opacity:.7}}
.btn.sm{{padding:5px 10px;font-size:13px}}.btn.ghost{{background:transparent;border:1px solid var(--line);color:var(--mut)}}
.btn:disabled{{opacity:.4;cursor:default;filter:none}}.btn.on{{background:#14532d;color:#bbf7d0}}
.side-a{{display:flex;gap:8px;align-items:center;flex-shrink:0}}
.wl{{border-top:1px solid var(--line);padding:10px 12px}}
.wl-h{{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:14px;margin-bottom:8px;flex-wrap:wrap}}
.wl-i{{display:flex;flex-wrap:wrap;gap:6px;max-height:150px;overflow-y:auto}}
.chip{{display:inline-flex;align-items:center;gap:6px;background:#1c2029;border:1px solid var(--line);border-radius:14px;padding:3px 6px 3px 10px;font-size:13px;cursor:pointer;direction:ltr}}
.chip:hover{{border-color:var(--acc)}}.chip i{{font-style:normal;color:var(--mut);padding:0 4px;border-radius:50%}}.chip i:hover{{color:var(--dn)}}
.wl-e{{color:var(--mut);font-size:12px}}
.side{{max-height:calc(100vh - 24px);overflow-y:auto}}
.newsh{{padding:8px 12px;border-top:1px solid var(--line);font-size:14px;display:flex;justify-content:space-between;gap:8px}}.newsh span{{color:var(--mut);font-size:12px}}
#news{{height:400px;overflow-y:auto}}
.nl{{padding:4px 12px 10px}}.ni{{padding:8px 0;border-bottom:1px solid var(--line);direction:ltr;text-align:left}}
.ni a{{color:var(--txt);font-weight:600;font-size:13px;line-height:1.4}}.ni a:hover{{color:var(--acc)}}
.ni .meta{{color:var(--mut);font-size:11px;margin-bottom:2px}}.ni .su{{color:var(--mut);font-size:12px;margin-top:3px;line-height:1.4}}
.ni .fresh{{background:#14532d;color:#bbf7d0;border-radius:5px;padding:0 5px;margin-right:6px;font-size:10px}}
.nlinks{{padding:8px 12px;font-size:12px;color:var(--mut);border-top:1px solid var(--line)}}.nlinks a{{font-weight:400;margin:0 4px}}#news .hint{{height:100%;display:flex;align-items:center;justify-content:center;color:var(--mut);font-size:13px;padding:16px;text-align:center}}
.mvnote{{color:var(--mut);font-size:13px;margin:-4px 0 12px;line-height:1.6}}.mvnote .warn{{color:#fbbf24}}
.stat.g b{{color:var(--up)}}.stat.l b{{color:var(--dn)}}.star{{color:#facc15;margin-inline-start:4px}}
@media(max-width:1000px){{.layout{{grid-template-columns:1fr}}.side{{order:-1;top:0;z-index:5}}#chart,.side .hint{{height:300px}}.wl-i{{max-height:64px}}}}
</style></head><body><div class="wrap">
<h1>סורק מניות ליד SMA 150</h1>
<div class="sub">עודכן: {now:%d/%m/%Y %H:%M} (שעון ישראל) · {price_note} · מתעדכן אוטומטית כל חצי שעה בימי מסחר, מפתיחת הטרום מסחר ועד הסגירה (רענון עם Ctrl+F5)<br>{params}</div>
<div class="stats">
<div class="stat g"><b id="sg">-</b><span>GAINERS (‎+5%)</span></div>
<div class="stat l"><b id="sl2">-</b><span>LOSERS (‎-5%)</span></div>
<div class="stat"><b id="ssma">{n_sma}</b><span>ליד SMA150</span></div>
<div class="stat"><b>{n_ch}</b><span>בתבנית גרף</span></div>
<div class="stat"><b>{sum(1 for r in records if r['new'])}</b><span>חדשות מאתמול</span></div>
<div class="stat"><b>{n_universe:,}</b><span>מניות נסרקו</span></div>
<div class="stat"><b>{n_pm:,}</b><span>עם מחיר מהיום</span></div>
</div>
<div class="bar">
<label>סריקה <select id="mode"><option value="sma" selected>ליד SMA150</option><optgroup label="תנועה היום (מתעדכן חי)"><option value="gainers">GAINERS - עולות 5%+</option><option value="losers">LOSERS - יורדות 5%+</option></optgroup><option value="all">כל התבניות</option><optgroup label="תבנית גרף">{pat_opts}</optgroup></select></label>
<label class="patf" style="display:none">מצב <select id="chs"><option value="">לפני פריצה + פריצה</option><option value="setup">רק לפני פריצה</option><option value="breakout">רק פריצה</option></select></label>
<label class="patf" style="display:none"><input type="checkbox" id="andsma"> וגם ליד SMA150</label>
<input id="q" placeholder="חיפוש סימול / שם">
<label class="nmv"><input type="checkbox" id="onlyNew"> רק חדשות</label>
<label class="smaf">שיפוע מינימלי <select id="slope"><option value="-99">הכל</option><option value="1">1%+</option><option value="3">3%+</option><option value="5">5%+</option></select></label>
<label class="smaf">טווח מרחק <select id="dist"><option value="0,2" selected>0% עד +2%</option><option value="-2,2">-2% עד +2%</option><option value="-2,4">-2% עד +4%</option><option value="-99,99">הכל</option></select></label>
<button class="btn" id="xls" type="button">ייצוא לאקסל</button>
<span class="cnt" id="cnt"></span>
</div>
<div class="mvnote" id="mvnote" style="display:none"></div>
<div class="layout"><div class="tbl"><table><thead><tr>
<th data-k="t">סימול</th><th data-k="n">שם</th><th data-k="p">מחיר</th><th data-k="pm" title="שינוי היום (כולל טרום מסחר) מול הסגירה האחרונה">היום %</th><th data-k="s">SMA150</th>
<th data-k="d">מרחק %</th><th data-k="sl">שיפוע SMA %</th><th data-k="a">ימים מעל (20)</th><th data-k="pd" title="תבניות גרף שזוהו ומרחק המחיר מקו הפריצה (העבר עכבר לפרטים)">תבניות</th><th data-k="vr" title="נפח המסחר ביום המסחר האחרון ביחס לממוצע 50 הימים">נפח ×</th><th data-k="m">שווי שוק $B</th><th data-k="x">בורסה</th>
</tr></thead><tbody id="tb"></tbody></table></div>
<div class="side"><div class="side-h"><div><b id="cs">גרף</b> <span class="nm" id="cn"></span></div><div class="side-a"><a id="ctv" target="_blank" style="display:none">TradingView ↗</a><button class="btn sm" id="addb" type="button" disabled>+ הוסף</button></div></div>
<div id="pinfo" class="pinfo" style="display:none"></div>
<div id="chart"><div class="hint">לחץ על שורה בטבלה כדי להציג כאן גרף יומי עם SMA150</div></div>
<div class="newsh"><b>חדשות</b><span id="newsn">החדשות האחרונות למעלה</span></div>
<div id="news"><div class="hint">לחץ על מניה כדי לראות את החדשות האחרונות עליה - למשל מה גרם לגאפ</div></div>
<div class="wl"><div class="wl-h"><b>הרשימה שלי (<span id="wlc">0</span>)</b><span><button class="btn sm" id="wlx" type="button">ייצוא ל-TradingView</button> <button class="btn sm ghost" id="wlclr" type="button">נקה</button></span></div>
<div class="wl-i" id="wli"></div></div></div>
</div>
<div class="sub" style="margin-top:12px">לחיצה על שורה מציגה גרף בצד · ↗ פותח ב-TradingView · לחיצה על כותרת עמודה ממיינת · "סריקה" מחליף בין רשימת SMA150 לתבניות הגרף (כל התבניות או תבנית אחת) · עמודת "תבניות" מציגה כל תבנית שזוהתה - צהוב = לפני פריצה, ירוק = פריצה - ואת המרחק מקו הפריצה (העבר עכבר או לחץ על השורה לקו הפריצה והיעד הטכני) · "נפח ×" = נפח המסחר של יום המסחר האחרון ביחס לממוצע 50 יום (ירוק מ-1.5 ומעלה) · הייצוא לאקסל כולל את הרשימה המסוננת · "הוסף" שומר את המניה המסומנת ב"הרשימה שלי" (נשמר בדפדפן הזה) · "ייצוא ל-TradingView" מוריד קובץ txt לייבוא כ-Watchlist · GAINERS / LOSERS = מניות שעלו או ירדו 5% ומעלה מול הסגירה הקודמת (כולל טרום מסחר), עם שווי שוק מעל $1B ומחיר מעל $10, בלי תנאי SMA150 - הרשימה נטענת מחדש בכל רענון ובכל דקה · חלון "חדשות" מתחת לגרף מציג את הכותרות האחרונות על המניה המסומנת · אין לראות בכך המלצת השקעה</div>
</div>
<script src="https://cdn.jsdelivr.net/npm/xlsx@0.18.5/dist/xlsx.full.min.js"></script>
<script src="https://s3.tradingview.com/tv.js"></script>
<script>
const D={payload};
const PREV=new Set({json.dumps(sorted(prev))});
const DATA_DATE={json.dumps(str(data_date))};
let sk="d",asc=true,cur=[],selT=null;
const MV_URL="https://raw.githubusercontent.com/{repo}/live/movers.json";
let M=null,mvErr=null;
const isMv=()=>{{const v=document.getElementById("mode").value;return v==="gainers"||v==="losers"}};
const num=(v,d=2)=>v==null?'<span style="color:var(--mut)">-</span>':v.toFixed(d);
const fs=v=>v==null?'<span style="color:var(--mut)">-</span>':f(v);
const pn=v=>v==null?'':v>=0?'pos':'neg';
function findX(t){{return cur.find(x=>x.t===t)||D.find(x=>x.t===t)}}
async function loadMovers(){{
 try{{const r=await fetch(MV_URL+"?t="+Date.now(),{{cache:"no-store"}});if(!r.ok)throw new Error(r.status);M=await r.json();mvErr=null}}
 catch(e){{mvErr="לא הצלחתי לטעון את רשימת GAINERS / LOSERS ("+e.message+"). היא נוצרת בסריקה הראשונה אחרי העדכון."}}
 updMv();if(isMv()||document.getElementById("mode").value==="sma")render();
}}
function nyNow(){{const p=Object.fromEntries(new Intl.DateTimeFormat("en-CA",{{timeZone:"America/New_York",year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hourCycle:"h23",weekday:"short"}}).formatToParts(new Date()).map(x=>[x.type,x.value]));
 return {{d:`${{p.year}}-${{p.month}}-${{p.day}}`,hm:+p.hour*100+ +p.minute,wd:p.weekday}}}}
// the lists are shown only if they are from today (New York date); otherwise a waiting message
function mvWait(){{if(!M)return null;const n=nyNow();if(M.ny.slice(0,10)===n.d)return null;
 if(n.wd==="Sat"||n.wd==="Sun")return "אין מסחר היום (סוף שבוע). הרשימה הבאה תופיע ביום המסחר הבא, דקות אחרי פתיחת הטרום מסחר (11:00 שעון ישראל).";
 if(n.hm<400)return "הטרום מסחר עוד לא נפתח. רשימת GAINERS / LOSERS של היום תופיע כמה דקות אחרי 11:00 שעון ישראל.";
 return "מכין את הרשימה של היום - היא תופיע תוך כמה דקות. הדף מתעדכן לבד כל דקה, אין צורך לרענן.";}}
// live SMA150 list (recomputed every minute by movers.py), used when it is from today and fresh
function smaLive(){{if(!M||!M.sma||mvWait())return null;if((Date.now()-Date.parse(M.utc))/60000>15)return null;return M.sma}}
function liveSmaRecords(){{return smaLive().map(m=>{{const b=D.find(x=>x.t===m.t)||{{}};
 return {{...b,t:m.t,n:b.n||m.n,p:m.p,s:m.s,d:m.d,sl:m.sl,a:m.a,pm:m.c,m:b.m??m.m,x:b.x||m.x,ok:true,new:!PREV.has(m.t),
  tv:m.t.replace("-","."),pt:b.pt||[],_pts:b._pts||[],vr:b.vr??null,pd:b.pd??null}}}})}}
function updMv(){{
 const w=mvWait(),sl=smaLive();document.getElementById("ssma").textContent=sl?sl.length:{n_sma};
 document.getElementById("sg").textContent=M&&!w?M.gainers.length:"-";document.getElementById("sl2").textContent=M&&!w?M.losers.length:"-";
 if(document.getElementById("mode").value==="sma"){{const el=document.getElementById("mvnote");el.style.display="";
  el.innerHTML=sl?`רשימת SMA150 מחושבת מחדש כל דקה לפי המחיר העדכני · עודכנה ב-<b dir="ltr">${{M.il}}</b> (שעון ישראל, עסקה אחרונה <bdi dir="ltr">${{M.last||"-"}}</bdi> ניו יורק)`
   :`רשימת SMA150 מהסריקה האחרונה (מתעדכנת כל דקה בשעות 11:00-23:30)`;return}}
 const el=document.getElementById("mvnote");el.style.display=isMv()?"":"none";
 if(mvErr){{el.innerHTML='<span class="warn">'+mvErr+'</span>';return}}if(!M){{el.textContent="טוען...";return}}
 if(w){{el.innerHTML='<span class="warn">'+w+'</span>';return}}
 const age=Math.round((Date.now()-Date.parse(M.utc))/60000);
 el.innerHTML=`GAINERS / LOSERS עודכנו ב-<b dir="ltr">${{M.il}}</b> (שעון ישראל${{age>=0?`, לפני ${{age}} דק'`:''}}) · עסקה אחרונה <bdi dir="ltr">${{M.last||"-"}}</bdi> שעון ניו יורק · ${{M.traded.toLocaleString()}} מניות נסחרו היום · שינוי של ${{M.move}}% ומעלה מול הסגירה הקודמת`+
  (age>10?' · <span class="warn">הרשימה לא מתעדכנת כרגע (מחוץ לשעות 11:00-23:30 או שאין מסחר) - מוצג המצב האחרון</span>':'');
}}
const tb=document.getElementById("tb");
function f(v){{return (v>0?"+":"")+v.toFixed(2)}}
function render(){{
 const q=document.getElementById("q").value.trim().toLowerCase();
 const on=document.getElementById("onlyNew").checked;
 const ms=+document.getElementById("slope").value;
 const [lo,hi]=document.getElementById("dist").value.split(",").map(Number);
 const mode=document.getElementById("mode").value,chs=document.getElementById("chs").value,andsma=document.getElementById("andsma").checked;
 const mv=mode==="gainers"||mode==="losers";const isPat=mode!=="sma"&&!mv;
 document.querySelectorAll(".nmv").forEach(l=>l.style.display=mv?"none":"");updMv();
 document.querySelectorAll(".patf").forEach(l=>l.style.display=isPat?"":"none");
 document.querySelectorAll(".smaf").forEach(l=>l.style.display=mv?"none":(!isPat||andsma)?"":"none");
 const smaPass=x=>x.ok&&x.sl>=ms&&x.d>=lo&&x.d<=hi;
 const pats=x=>x.pt.filter(p=>(mode==="all"||p.k===mode)&&(!chs||p.s===chs));
 D.forEach(x=>{{const m=isPat?pats(x):x.pt;x._pts=m;x.pd=m.length?m.reduce((a,p)=>Math.abs(p.d)<Math.abs(a)?p.d:a,m[0].d):null}});
 let r;
 if(mv){{
  const w=mvWait();
  if(!M||w){{tb.innerHTML=`<tr><td colspan="12" class="empty">${{mvErr||w||"טוען..."}}</td></tr>`;cur=[];document.getElementById("cnt").textContent="";return}}
  r=(mode==="gainers"?M.gainers:M.losers).map(m=>{{const d=D.find(x=>x.t===m.t)||{{}};
   return {{t:m.t,n:m.n,p:m.p,pm:m.c,pc:m.pc,v:m.v,s:d.s??null,d:d.d??null,sl:d.sl??null,a:d.a??null,pt:d.pt||[],_pts:d.pt||[],pd:null,nw:m.news||null,vr:null,m:m.m,x:m.x,tv:m.t.replace("-","."),new:false,ok:!!d.ok}}}})
   .filter(x=>!q||x.t.toLowerCase().includes(q)||x.n.toLowerCase().includes(q));
 }}else r=(!isPat&&smaLive()?liveSmaRecords():D).filter(x=>(!q||x.t.toLowerCase().includes(q)||x.n.toLowerCase().includes(q))&&(!on||x.new)&&
  (isPat?(x._pts.length&&(!andsma||smaPass(x))):smaPass(x)));
 r.sort((a,b)=>{{let A=a[sk],B=b[sk];if((sk==="d"||sk==="pd")&&A!=null&&B!=null){{A=Math.abs(A);B=Math.abs(B)}}if(A==null)A=asc?1e9:-1e9;if(B==null)B=asc?1e9:-1e9;return (A>B?1:A<B?-1:0)*(asc?1:-1)}});
 cur=r;document.getElementById("cnt").textContent=r.length+" מניות ברשימה";
 if(!r.length){{tb.innerHTML='<tr><td colspan="12" class="empty">אין תוצאות</td></tr>';return}}
 tb.innerHTML=r.map(x=>`<tr data-t="${{x.t}}" class="${{x.t===selT?'sel':''}}"><td><b>${{x.t}}</b><a class="ext" target="_blank" title="פתח ב-TradingView" href="https://www.tradingview.com/chart/?symbol=${{tvSym(x)}}">↗</a>${{inWL(x.t)?'<span class="star" title="ברשימה שלי">★</span>':''}}${{x.new?'<span class="badge">חדש</span>':''}}</td>
 <td class="name" title="${{x.n}}">${{x.n}}</td><td class="num">${{x.p.toFixed(2)}}</td><td class="num ${{pn(x.pm)}}"${{x.pc!=null?` title="סגירה קודמת ${{x.pc.toFixed(2)}}"`:''}}>${{fs(x.pm)}}</td><td class="num">${{num(x.s)}}</td>
 <td class="num ${{pn(x.d)}}">${{fs(x.d)}}</td><td class="num ${{pn(x.sl)}}">${{fs(x.sl)}}</td><td class="num">${{x.a??'-'}}</td><td class="pts">${{patCell(x)}}</td><td class="num ${{x.vr>=1.5?'pos':''}}">${{x.vr==null?'':x.vr.toFixed(1)}}</td>
 <td class="num">${{x.m.toFixed(1)}}</td><td>${{x.x}}</td></tr>`).join("");
}}
const PN={pnames};const SN={{setup:"לפני פריצה",breakout:"פריצה"}};
function ptip(p){{return `${{PN[p.k]}} · ${{SN[p.s]}} · קו פריצה ${{p.lv.toFixed(2)}} (${{f(p.d)}}%) · יעד טכני ${{p.tg.toFixed(2)}} · ${{p.info}}`}}
function patCell(x){{const m=x._pts||x.pt;if(!m.length)return "";
 return m.map(p=>`<span class="pt" title="${{ptip(p)}}"><span class="ch ${{p.s}}">${{PN[p.k]}}</span><bdi dir="ltr">${{f(p.d)}}%</bdi></span>`).join(" ")}}
function showInfo(x){{const el=document.getElementById("pinfo");if(!x.pt.length){{el.style.display="none";return}}
 el.style.display="";el.innerHTML=x.pt.map(p=>`<div><span class="ch ${{p.s}}">${{PN[p.k]}} · ${{SN[p.s]}}</span> קו פריצה <b dir="ltr">${{p.lv.toFixed(2)}}</b> (<bdi dir="ltr">${{f(p.d)}}%</bdi>) · יעד <b dir="ltr">${{p.tg.toFixed(2)}}</b><br><span class="pi">${{p.info}}</span></div>`).join("")}}
function tvSym(x){{const e=x.x||"";const p=e.startsWith("Nasdaq")?"NASDAQ:":e==="NYSE"?"NYSE:":e.includes("American")?"AMEX:":"";return p+x.tv}}
function show(x){{
 selT=x.t;document.querySelectorAll("#tb tr").forEach(tr=>tr.classList.toggle("sel",tr.dataset.t===x.t));
 document.getElementById("cs").textContent=x.t;document.getElementById("cn").textContent=x.n;
 updAdd();showInfo(x);
 const a=document.getElementById("ctv");a.href="https://www.tradingview.com/chart/?symbol="+tvSym(x);a.style.display="";
 showNews(x);
 const c=document.getElementById("chart");c.innerHTML="";
 if(!window.TradingView){{c.innerHTML='<div class="hint">הגרף לא נטען. אפשר לפתוח ב-TradingView בקישור למעלה.</div>';return}}
 new TradingView.widget({{container_id:"chart",autosize:true,symbol:tvSym(x),interval:"D",range:"12M",theme:"dark",style:"1",locale:"he_IL",
  hide_top_toolbar:true,hide_legend:false,allow_symbol_change:false,save_image:false,
  studies:[{{id:"MASimple@tv-basicstudies",inputs:{{length:150}}}}]}});
}}
function ago(iso){{const m=(Date.now()-Date.parse(iso))/60000;if(!(m>=0))return "";
 return m<60?`${{Math.round(m)}}m ago`:m<1440?`${{Math.round(m/60)}}h ago`:`${{Math.round(m/1440)}}d ago`}}
function esc(t){{return String(t).replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}})[c])}}
function newsLinks(x){{const t=encodeURIComponent(x.t);
 return `<div class="nlinks">עוד חדשות: <a target="_blank" href="https://finance.yahoo.com/quote/${{t}}/news/">Yahoo</a>·<a target="_blank" href="https://finviz.com/quote.ashx?t=${{t}}">Finviz</a>·<a target="_blank" href="https://www.google.com/search?tbm=nws&q=${{t}}+stock">Google</a>·<a target="_blank" href="https://www.tradingview.com/symbols/${{tvSym(x).replace(':','-')}}/news/">TradingView</a></div>`}}
function showNews(x){{
 const nw=document.getElementById("news");
 if(!x.nw){{const m=M&&[...M.gainers,...M.losers].find(r=>r.t===x.t);if(m)x.nw=m.news}}
 if(x.nw&&x.nw.length){{
  document.getElementById("newsn").textContent=x.t+" · Yahoo Finance";
  nw.innerHTML='<div class="nl">'+x.nw.map(n=>{{const h=(Date.now()-Date.parse(n.tm))/3600000;
   return `<div class="ni"><div class="meta">${{h<24?'<span class="fresh">24h</span>':''}}${{esc(n.pu)}} · ${{ago(n.tm)}}</div><a target="_blank" href="${{esc(n.u)}}">${{esc(n.ti)}}</a>${{n.su?`<div class="su">${{esc(n.su)}}</div>`:''}}</div>`}}).join("")+'</div>'+newsLinks(x);
  return}}
 if(x.nw){{document.getElementById("newsn").textContent=x.t;nw.innerHTML='<div class="hint">לא נמצאו כותרות ב-Yahoo Finance למניה הזו</div>'+newsLinks(x);return}}
 document.getElementById("newsn").textContent=x.t+" · מ-TradingView (רק כתבות נבחרות)";
 nw.innerHTML='<div class="tradingview-widget-container" style="height:340px"><div class="tradingview-widget-container__widget" style="height:100%"></div></div>';
 const sc=document.createElement("script");sc.src="https://s3.tradingview.com/external-embedding/embed-widget-timeline.js";sc.async=true;
 sc.text=JSON.stringify({{feedMode:"symbol",symbol:tvSym(x),isTransparent:true,displayMode:"regular",width:"100%",height:"100%",colorTheme:"dark",locale:"en"}});
 nw.firstChild.appendChild(sc);nw.insertAdjacentHTML("beforeend",newsLinks(x));
}}
let WL=[];try{{WL=JSON.parse(localStorage.getItem("sma150_wl")||"[]")}}catch(e){{WL=[]}}
function saveWL(){{try{{localStorage.setItem("sma150_wl",JSON.stringify(WL))}}catch(e){{}}}}
function inWL(t){{return WL.some(w=>w.t===t)}}
function updAdd(){{const b=document.getElementById("addb");if(!selT){{b.disabled=true;return}}b.disabled=false;const on=inWL(selT);b.textContent=on?"✓ ברשימה":"+ הוסף";b.classList.toggle("on",on);b.title=on?"לחץ להסרה מהרשימה":"הוסף את המניה לרשימה שלי"}}
function drawWL(){{
 document.getElementById("wlc").textContent=WL.length;
 const box=document.getElementById("wli");
 box.innerHTML=WL.length?WL.map(w=>`<span class="chip" data-t="${{w.t}}">${{w.t}}<i data-del="${{w.t}}" title="הסר">×</i></span>`).join(""):'<span class="wl-e">בחר מניה בטבלה ולחץ "הוסף"</span>';
 document.getElementById("wlx").disabled=!WL.length;document.getElementById("wlclr").disabled=!WL.length;
}}
function toggleWL(t){{
 if(inWL(t))WL=WL.filter(w=>w.t!==t);else{{const x=findX(t);if(!x)return;WL.push({{t:x.t,s:tvSym(x)}})}}
 saveWL();drawWL();updAdd();render();
}}
document.getElementById("addb").onclick=()=>{{if(selT)toggleWL(selT)}};
document.getElementById("wli").addEventListener("click",e=>{{
 const del=e.target.closest("[data-del]");if(del){{e.stopPropagation();toggleWL(del.dataset.del);return}}
 const c=e.target.closest(".chip");if(!c)return;const x=findX(c.dataset.t);
 if(x)show(x);else{{window.open("https://www.tradingview.com/chart/?symbol="+WL.find(w=>w.t===c.dataset.t).s,"_blank")}}
}});
document.getElementById("wlclr").onclick=()=>{{if(confirm("לנקות את כל הרשימה?")){{WL=[];saveWL();drawWL();updAdd();render()}}}};
document.getElementById("wlx").onclick=()=>{{
 if(!WL.length)return;
 const blob=new Blob([WL.map(w=>w.s).join(",")],{{type:"text/plain;charset=utf-8"}});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="sma150_tradingview_"+DATA_DATE+".txt";a.click();
}};
drawWL();
tb.addEventListener("click",e=>{{if(e.target.closest("a"))return;const tr=e.target.closest("tr[data-t]");if(!tr)return;const x=findX(tr.dataset.t);if(x)show(x)}});
document.getElementById("xls").onclick=()=>{{
 const H=["סימול","שם","מחיר","היום %","SMA150","מרחק %","שיפוע SMA %","ימים מעל (20)","שווי שוק $B","בורסה","חדש","נפח ×","תבניות","קו פריצה","מרחק מקו פריצה %","יעד טכני","פרטי תבנית"];
 const rows=cur.map(x=>[x.t,x.n,x.p,x.pm??"",x.s,x.d,x.sl,x.a,x.m,x.x,x.new?"כן":"",x.vr??"",(x._pts||x.pt).map(p=>PN[p.k]+" ("+SN[p.s]+")").join(", "),
  (x._pts||x.pt).map(p=>p.lv).join(", "),(x._pts||x.pt).map(p=>p.d).join(", "),(x._pts||x.pt).map(p=>p.tg).join(", "),(x._pts||x.pt).map(p=>p.info).join(" | ")]);
 const fn="sma150_"+DATA_DATE;
 if(window.XLSX){{const ws=XLSX.utils.aoa_to_sheet([H,...rows]);ws["!cols"]=[8,32,9,8,9,9,11,12,11,12,6,7,30,12,14,12,50].map(w=>({{wch:w}}));
  const wb=XLSX.utils.book_new();wb.Workbook={{Views:[{{RTL:true}}]}};XLSX.utils.book_append_sheet(wb,ws,"SMA150");XLSX.writeFile(wb,fn+".xlsx");return}}
 const esc=v=>{{v=String(v);return /[",\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}};
 const blob=new Blob(["\\ufeff"+[H,...rows].map(r=>r.map(esc).join(",")).join("\\n")],{{type:"text/csv;charset=utf-8"}});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=fn+".csv";a.click();
}};
document.querySelectorAll("th").forEach(th=>th.onclick=()=>{{const k=th.dataset.k;asc=sk===k?!asc:true;sk=k;render()}});
["q","onlyNew","slope","dist","chs","andsma"].forEach(id=>document.getElementById(id).addEventListener("input",render));
document.getElementById("mode").addEventListener("input",e=>{{const v=e.target.value;
 if(v==="gainers"||v==="losers"){{sk="pm";asc=v==="losers";render();loadMovers();return}}if(sk==="pm"){{sk="d";asc=true}}
 const pat=v!=="sma";if(pat&&sk==="d"){{sk="pd";asc=true}}if(!pat&&sk==="pd"){{sk="d";asc=true}}render()}});
render();loadMovers();setInterval(loadMovers,60000);
</script></body></html>"""


# ------------------------------------------------------------ main
def main():
    os.makedirs(HISTORY_DIR, exist_ok=True)
    log("1) Universe")
    uni = load_universe()
    log("2) Prices")
    closes = download_closes(uni["Ticker"].tolist())
    if len(closes) < 0.5 * len(uni):
        sys.exit(f"Only {len(closes)} / {len(uni)} price series downloaded - aborting, page left unchanged")
    pm_info, pm_time = {}, None
    if USE_PREMARKET:
        log("2b) Pre-market prices")
        try:
            closes, pm_info, pm_time = apply_premarket(closes)
        except Exception as e:
            log(f"  pre-market step failed ({e}); using closing prices")
    log("3) Scan")
    res = scan(uni, closes, pm_info)
    # "new" = not in the list of the previous trading day (not the previous run, which may be from today)
    prev = set()
    if not res.empty:
        day = res["Last_Date"].max()
        older = sorted(f for f in os.listdir(HISTORY_DIR) if f.endswith(".csv") and f[:-4] < day)
        if older:
            prev = set(pd.read_csv(os.path.join(HISTORY_DIR, older[-1]))["Ticker"])
        elif os.path.exists(RESULTS_CSV):
            prev = set(pd.read_csv(RESULTS_CSV)["Ticker"])
    if not res.empty:
        res.to_csv(RESULTS_CSV, index=False)
        res.to_csv(os.path.join(HISTORY_DIR, f"{res['Last_Date'].max()}.csv"), index=False)
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(build_html(res, prev, len(uni), len(closes), pm_time, len(pm_info)))
    log(f"Done: {len(res)} matches")


if __name__ == "__main__":
    main()
