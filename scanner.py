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
    try:
        uni = get_universe()
        if len(uni) > 200:
            uni.to_csv(UNIVERSE_CACHE, index=False)
            return uni
        raise RuntimeError("universe too small")
    except Exception as e:
        log(f"  universe fetch failed ({e}); using cached list")
        if os.path.exists(UNIVERSE_CACHE):
            return pd.read_csv(UNIVERSE_CACHE)
        raise


# ------------------------------------------------------------ prices
def download_closes(tickers, chunk=100):
    out = {}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                data = yf.download(batch, period="14mo", interval="1d", auto_adjust=True,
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
            except KeyError:
                pass
        log(f"  prices: {min(i + chunk, len(tickers))} / {len(tickers)}")
    return out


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


def scan(uni, closes):
    rows = []
    for t, s in closes.items():
        m = analyze(s)
        if not m or m["Price"] < MIN_PRICE:
            continue
        if MIN_DIST <= m["Dist_%"] <= MAX_DIST and m["Slope_%"] >= MIN_SLOPE:
            rows.append({"Ticker": t, **m})
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res = res.merge(uni, on="Ticker", how="left")
    return res.sort_values("Dist_%", key=lambda s: s.abs()).reset_index(drop=True)


# ------------------------------------------------------------ html
def tv_symbol(t):
    return t.replace("-", ".")


def build_html(res: pd.DataFrame, prev: set, n_universe: int, n_priced: int) -> str:
    now = dt.datetime.now(ZoneInfo("Asia/Jerusalem"))
    data_date = res["Last_Date"].max() if not res.empty else "-"
    records = []
    for _, r in res.iterrows():
        records.append({
            "t": r["Ticker"], "n": str(r.get("Name", "") or ""), "p": r["Price"],
            "s": r["SMA150"], "d": r["Dist_%"], "sl": r["Slope_%"], "a": int(r["Above_20d"]),
            "m": float(r.get("MarketCap_B", 0) or 0), "x": str(r.get("Exchange", "") or ""),
            "new": r["Ticker"] not in prev, "tv": tv_symbol(r["Ticker"]),
        })
    payload = json.dumps(records, ensure_ascii=False)
    ltr = lambda x: f'<bdi dir="ltr">{x}</bdi>'
    params = (f"מחיר מעל {ltr(f'${MIN_PRICE:g}')} · שווי שוק מעל {ltr(f'${MIN_MCAP/1e9:g}B')} · "
              f"מרחק מ-SMA{SMA_LEN}: בין {ltr(f'{MIN_DIST:g}%')} ל-{ltr(f'+{MAX_DIST:g}%')} · "
              f"שיפוע SMA ב-{SLOPE_DAYS} ימים: לפחות {ltr(f'{MIN_SLOPE:g}%')}")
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
</style></head><body><div class="wrap">
<h1>סורק מניות ליד SMA 150</h1>
<div class="sub">עודכן: {now:%d/%m/%Y %H:%M} (שעון ישראל) · נתוני סגירה של {html.escape(str(data_date))}<br>{params}</div>
<div class="stats">
<div class="stat"><b>{len(res)}</b><span>מניות שעברו</span></div>
<div class="stat"><b>{sum(1 for r in records if r['new'])}</b><span>חדשות מאתמול</span></div>
<div class="stat"><b>{n_universe:,}</b><span>מניות נסרקו</span></div>
</div>
<div class="bar">
<input id="q" placeholder="חיפוש סימול / שם">
<label><input type="checkbox" id="onlyNew"> רק חדשות</label>
<label>שיפוע מינימלי <select id="slope"><option value="-99">הכל</option><option value="1">1%+</option><option value="3">3%+</option><option value="5">5%+</option></select></label>
<label>מרחק מקסימלי <select id="dist"><option value="99">הכל</option><option value="2">2%</option><option value="4">4%</option></select></label>
</div>
<div class="tbl"><table><thead><tr>
<th data-k="t">סימול</th><th data-k="n">שם</th><th data-k="p">מחיר</th><th data-k="s">SMA150</th>
<th data-k="d">מרחק %</th><th data-k="sl">שיפוע SMA %</th><th data-k="a">ימים מעל (20)</th><th data-k="m">שווי שוק $B</th><th data-k="x">בורסה</th>
</tr></thead><tbody id="tb"></tbody></table></div>
<div class="sub" style="margin-top:12px">לחיצה על סימול פותחת גרף ב-TradingView · לחיצה על כותרת עמודה ממיינת · אין לראות בכך המלצת השקעה</div>
</div>
<script>
const D={payload};
let sk="d",asc=true;
const tb=document.getElementById("tb");
function f(v){{return (v>0?"+":"")+v.toFixed(2)}}
function render(){{
 const q=document.getElementById("q").value.trim().toLowerCase();
 const on=document.getElementById("onlyNew").checked;
 const ms=+document.getElementById("slope").value, md=+document.getElementById("dist").value;
 let r=D.filter(x=>(!q||x.t.toLowerCase().includes(q)||x.n.toLowerCase().includes(q))&&(!on||x.new)&&x.sl>=ms&&Math.abs(x.d)<=md);
 r.sort((a,b)=>{{let A=a[sk],B=b[sk];if(sk==="d"){{A=Math.abs(A);B=Math.abs(B)}}return (A>B?1:A<B?-1:0)*(asc?1:-1)}});
 if(!r.length){{tb.innerHTML='<tr><td colspan="9" class="empty">אין תוצאות</td></tr>';return}}
 tb.innerHTML=r.map(x=>`<tr><td><a target="_blank" href="https://www.tradingview.com/chart/?symbol=${{x.tv}}">${{x.t}}</a>${{x.new?'<span class="badge">חדש</span>':''}}</td>
 <td class="name" title="${{x.n}}">${{x.n}}</td><td class="num">${{x.p.toFixed(2)}}</td><td class="num">${{x.s.toFixed(2)}}</td>
 <td class="num ${{x.d>=0?'pos':'neg'}}">${{f(x.d)}}</td><td class="num pos">${{f(x.sl)}}</td><td class="num">${{x.a}}</td>
 <td class="num">${{x.m.toFixed(1)}}</td><td>${{x.x}}</td></tr>`).join("");
}}
document.querySelectorAll("th").forEach(th=>th.onclick=()=>{{const k=th.dataset.k;asc=sk===k?!asc:true;sk=k;render()}});
["q","onlyNew","slope","dist"].forEach(id=>document.getElementById(id).addEventListener("input",render));
render();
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
    log("3) Scan")
    res = scan(uni, closes)
    prev = set(pd.read_csv(RESULTS_CSV)["Ticker"]) if os.path.exists(RESULTS_CSV) else set()
    if not res.empty:
        res.to_csv(RESULTS_CSV, index=False)
        res.to_csv(os.path.join(HISTORY_DIR, f"{res['Last_Date'].max()}.csv"), index=False)
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(build_html(res, prev, len(uni), len(closes)))
    log(f"Done: {len(res)} matches")


if __name__ == "__main__":
    main()
