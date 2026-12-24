"""
GAINERS / LOSERS - live movers loop  ->  movers.json on the "live" branch

Runs inside GitHub Actions for up to RUN_MINUTES. Every ~CYCLE_SECONDS it takes today's
latest price (pre-market, regular session or after-hours) of every stock in docs/universe.csv
(US stocks with market cap > $1B), compares it with the previous regular-session close,
and publishes the stocks that moved at least MOVE_PCT up (gainers) or down (losers).

The page (docs/index.html) downloads movers.json every time it is opened or refreshed,
so the GAINERS / LOSERS lists are at most a minute or two old.
The file is force-pushed as a single commit to the "live" branch, so the repository does not grow.
"""

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from scanner import SMA_LEN, MIN_DIST, MAX_DIST, SLOPE_DAYS, MIN_SLOPE, yahoo_quotes

# ============================== CONFIG ==============================
MOVE_PCT = 5.0            # % move vs previous close (up = GAINERS, down = LOSERS)
MIN_PRICE = 10.0          # $ (current price)
RUN_MINUTES = 34          # safety limit for one run
END_MINUTES = (4, 34)     # end just before the next trigger (xx:05 / xx:35 New York) so runs finish cleanly
CYCLE_SECONDS = 60        # target time between two updates
STOP_NY = (16, 30)        # stop after 16:30 New York time
BRANCH = "live"
NEWS_MAX = 8              # headlines per stock (from Yahoo Finance)
NEWS_REFRESH = 600        # seconds before a stock's headlines are fetched again
# ====================================================================

NY = ZoneInfo("America/New_York")
IL = ZoneInfo("Asia/Jerusalem")
HERE = os.path.dirname(os.path.abspath(__file__))
UNIVERSE = os.path.join(HERE, "docs", "universe.csv")


def log(msg):
    print(msg, flush=True)


def _series(data, t, col, single):
    s = None
    for get in ((lambda: data[t][col]), (lambda: data[col])):
        try:
            s = get()
            break
        except (KeyError, TypeError):
            continue
    if s is None:
        return None
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s


def load_history(tickers, today, chunk=200):
    """Per ticker, from daily bars before today:
    prev[t] = last regular-session close (not adjusted - matches live prices),
    hist[t] = numpy array of adjusted closes (for SMA150)."""
    prev, hist, last = {}, {}, {}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        data = None
        for attempt in range(3):
            try:
                data = yf.download(batch, period="1y", interval="1d", auto_adjust=False,
                                   group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:
                log(f"  history batch retry {attempt + 1}: {e}")
                time.sleep(3)
        if data is None or data.empty:
            continue
        keep = np.array([d.date() < today for d in data.index])
        for t in batch:
            c = _series(data, t, "Close", len(batch) == 1)
            a = _series(data, t, "Adj Close", len(batch) == 1)
            if c is None:
                continue
            c = c[keep].dropna()
            if len(c):
                prev[t] = float(c.iloc[-1])
                last[t] = c.index[-1].date()
            a = (a[keep] if a is not None else c).dropna()
            if len(a) >= SMA_LEN + SLOPE_DAYS:
                hist[t] = a.to_numpy(dtype=float)
        log(f"  history: {min(i + chunk, len(tickers))} / {len(tickers)}")
    return prev, hist, last


def sma_now(arr):
    """Same numbers as scanner.analyze(): price, SMA150, distance %, slope %, days above SMA (of last 20)."""
    cs = np.concatenate([[0.0], np.cumsum(arr)])
    sma = lambda end: (cs[end] - cs[end - SMA_LEN]) / SMA_LEN       # SMA of arr[end-SMA_LEN:end]
    n = len(arr)
    s_now, s_then = sma(n), sma(n - SLOPE_DAYS)
    if not (s_now > 0 and s_then > 0):
        return None
    above = sum(1 for k in range(n - 20, n) if arr[k] > sma(k + 1))
    price = arr[-1]
    return price, s_now, (price / s_now - 1) * 100, (s_now / s_then - 1) * 100, above


def sma_list(uni, hist, prev, live):
    """Stocks that pass the SMA150 rule right now (today's price appended as today's bar)."""
    rows = []
    for t, h in hist.items():
        traded = t in live
        arr = np.append(h, live[t][0]) if traded else h
        r = sma_now(arr)
        if not r:
            continue
        price, s, d, sl, above = r
        if price < MIN_PRICE or not (MIN_DIST <= d <= MAX_DIST and sl >= MIN_SLOPE):
            continue
        info = uni.loc[t]
        rows.append({"t": t, "n": str(info.get("Name", "") or ""), "x": str(info.get("Exchange", "") or ""),
                     "m": round(float(info.get("MarketCap_B", 0) or 0), 1), "p": round(price, 2),
                     "s": round(s, 2), "d": round(d, 2), "sl": round(sl, 2), "a": int(above),
                     "c": round((live[t][0] / prev[t] - 1) * 100, 2) if traded and t in prev else None})
    rows.sort(key=lambda r: abs(r["d"]))
    return rows


def last_session_closes(tickers, today, chunk=150):
    """Close of the last regular session before today, taken from 5-minute bars.
    Yahoo's daily bars sometimes lag a day (e.g. early in the pre-market), so this is the reliable
    'previous close'. Returns {ticker: (date, close)}."""
    out = {}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        try:
            data = yf.download(batch, period="5d", interval="5m", prepost=False, auto_adjust=False,
                               group_by="ticker", threads=True, progress=False)
        except Exception as e:
            log(f"  last-session batch failed: {e}")
            continue
        if data is None or data.empty:
            continue
        idx = data.index
        idx = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(NY)
        mins = idx.hour * 60 + idx.minute
        mask = (idx.date < today) & (mins >= 9 * 60 + 30) & (mins < 16 * 60)
        for t in batch:
            c = _series(data, t, "Close", len(batch) == 1)
            if c is None:
                continue
            c = pd.Series(c.to_numpy(), index=idx)[mask].dropna()
            if len(c):
                out[t] = (c.index[-1].date(), float(c.iloc[-1]))
    return out


def live_prices(tickers, today, chunk=150):
    """Today's latest trade (any session) and today's volume, per ticker."""
    out, latest = {}, None
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        try:
            data = yf.download(batch, period="1d", interval="1m", prepost=True, auto_adjust=False,
                               group_by="ticker", threads=True, progress=False)
        except Exception as e:
            log(f"  live batch failed: {e}")
            continue
        if data is None or data.empty:
            continue
        idx = data.index
        idx = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(NY)
        mask = idx.date == today
        if not mask.any():
            continue
        for t in batch:
            c = _series(data, t, "Close", len(batch) == 1)
            if c is None:
                continue
            c = pd.Series(c.to_numpy(), index=idx)[mask].dropna()
            if c.empty:
                continue
            v = _series(data, t, "Volume", len(batch) == 1)
            vol = float(pd.Series(v.to_numpy(), index=idx)[mask].fillna(0).sum()) if v is not None else 0.0
            out[t] = (float(c.iloc[-1]), vol)
            ts = c.index[-1]
            latest = ts if latest is None or ts > latest else latest
    return out, latest


def _news_one(t):
    """Latest headlines for one ticker: [{"tm": iso, "ti": title, "pu": publisher, "u": url, "su": summary}]."""
    try:
        items = yf.Ticker(t).news or []
    except Exception:
        return None
    out = []
    for it in items:
        c = it.get("content") or it
        title = c.get("title")
        if not title:
            continue
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
               or c.get("link") or "")
        pub = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
        tm = c.get("pubDate") or c.get("displayTime")
        if not tm and c.get("providerPublishTime"):
            tm = dt.datetime.fromtimestamp(c["providerPublishTime"], dt.timezone.utc).isoformat()
        out.append({"tm": tm or "", "ti": title, "pu": pub, "u": url, "su": (c.get("summary") or "")[:240]})
    out.sort(key=lambda x: x["tm"], reverse=True)
    return out[:NEWS_MAX]


NEWS_CACHE = {}


def attach_news(rows):
    """Add 'news' to each mover row; headlines are cached for NEWS_REFRESH seconds."""
    now = time.time()
    need = [r["t"] for r in rows if now - NEWS_CACHE.get(r["t"], (0, None))[0] > NEWS_REFRESH]
    if need:
        with ThreadPoolExecutor(8) as ex:
            for t, items in zip(need, ex.map(_news_one, need)):
                if items is not None:
                    NEWS_CACHE[t] = (now, items)
    for r in rows:
        r["news"] = NEWS_CACHE.get(r["t"], (0, []))[1]


def publish(payload):
    """Force-push movers.json as a single commit to the live branch."""
    repo = os.environ.get("GITHUB_REPOSITORY")
    token = os.environ.get("GITHUB_TOKEN")
    if not repo or not token:
        path = os.path.join(HERE, "movers.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        log(f"  (no GitHub token - written to {path})")
        return
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "movers.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
        run = lambda *a: subprocess.run(a, cwd=d, check=True, capture_output=True, text=True)
        run("git", "init", "-q", "-b", BRANCH)
        run("git", "config", "user.name", "sma150-bot")
        run("git", "config", "user.email", "sma150-bot@users.noreply.github.com")
        run("git", "add", "movers.json")
        run("git", "commit", "-q", "-m", f"movers {payload['ny']}")
        run("git", "push", "-q", "-f", f"https://x-access-token:{token}@github.com/{repo}.git", f"{BRANCH}:{BRANCH}")


def row(t, info, price, prev, vol):
    return {"t": t, "n": str(info.get("Name", "") or ""), "x": str(info.get("Exchange", "") or ""),
            "m": round(float(info.get("MarketCap_B", 0) or 0), 1), "p": round(price, 2),
            "pc": round(prev, 2), "c": round((price / prev - 1) * 100, 2), "v": int(vol)}


def main():
    uni = pd.read_csv(UNIVERSE).drop_duplicates("Ticker").set_index("Ticker")
    tickers = uni.index.tolist()
    start = time.time()
    today = dt.datetime.now(NY).date()
    log(f"{len(tickers)} stocks · loading one year of daily closes")
    prev, hist, last = load_history(tickers, today)
    log(f"  {len(prev)} previous closes, {len(hist)} with enough history for SMA{SMA_LEN}")
    # if the daily bars miss the last session, add it from 5-minute bars
    sess = last_session_closes(tickers, today)
    fixed = 0
    for t, (d, close) in sess.items():
        if t not in last or last[t] < d:
            prev[t] = close
            if t in hist:
                hist[t] = np.append(hist[t], close)
            fixed += 1
    log(f"  last session from 5-minute bars: {len(sess)} stocks, {fixed} added (daily bars were behind)")
    if len(prev) < 0.5 * len(tickers):
        sys.exit("Too few previous closes - stopping")
    # end at the next xx:04:30 / xx:34:30 that is at least 8 minutes away
    n0 = dt.datetime.now(NY)
    ends = [n0.replace(minute=m, second=30, microsecond=0) + dt.timedelta(hours=h)
            for h in (0, 1) for m in END_MINUTES]
    deadline = min(e for e in ends if e - n0 >= dt.timedelta(minutes=8))
    log(f"  running until {deadline:%H:%M:%S} New York time")
    cycles = 0
    while True:
        now = dt.datetime.now(NY)
        if (now.hour, now.minute) > STOP_NY or time.time() - start > RUN_MINUTES * 60 or now >= deadline:
            break
        t0 = time.time()
        # live prices: Yahoo quotes first (they have pre-market prices even when Yahoo's minute bars
        # don't, e.g. on Christmas Eve); minute bars only if the quotes fail
        live, latest = {}, None
        try:
            qs = yahoo_quotes(list(prev))
        except Exception as e:
            log(f"  quotes failed: {e}")
            qs = {}
        for t, (price, vol, qprev, ts) in qs.items():
            live[t] = (price, vol)
            if qprev:
                prev[t] = qprev                      # official previous close
            latest = ts if latest is None or ts > latest else latest
        if not live:
            live, latest = live_prices(list(prev), today)
        if live:
            g, l = [], []
            for t, (price, vol) in live.items():
                if price < MIN_PRICE:
                    continue
                chg = (price / prev[t] - 1) * 100
                if chg >= MOVE_PCT:
                    g.append(row(t, uni.loc[t], price, prev[t], vol))
                elif chg <= -MOVE_PCT:
                    l.append(row(t, uni.loc[t], price, prev[t], vol))
            g.sort(key=lambda r: -r["c"])
            l.sort(key=lambda r: r["c"])
            try:
                attach_news(g + l)
            except Exception as e:
                log(f"  news failed: {e}")
            try:
                sma = sma_list(uni, hist, prev, live)
            except Exception as e:
                log(f"  SMA list failed: {e}")
                sma = None
            stamp = dt.datetime.now(dt.timezone.utc)
            payload = {"utc": stamp.isoformat(timespec="seconds"),
                       "ny": stamp.astimezone(NY).strftime("%Y-%m-%d %H:%M"),
                       "il": stamp.astimezone(IL).strftime("%d/%m/%Y %H:%M"),
                       "last": latest.strftime("%H:%M") if latest is not None else None,
                       "traded": len(live), "move": MOVE_PCT, "min_price": MIN_PRICE,
                       "gainers": g, "losers": l, "sma": sma}
            try:
                publish(payload)
                cycles += 1
                log(f"{payload['ny']} NY · {len(live)} traded · {len(g)} gainers · {len(l)} losers · "
                    f"{len(sma) if sma is not None else '-'} near SMA{SMA_LEN} "
                    f"({time.time() - t0:.0f}s)")
            except subprocess.CalledProcessError as e:
                log(f"  publish failed: {e.stderr.strip()[:300]}")
        else:
            log(f"{now:%H:%M} NY · no trades yet today")
        left = (deadline - dt.datetime.now(NY)).total_seconds()
        if left <= 15:
            break
        time.sleep(min(left - 10, max(5, CYCLE_SECONDS - (time.time() - t0))))
    log(f"Done: {cycles} updates")


if __name__ == "__main__":
    main()
