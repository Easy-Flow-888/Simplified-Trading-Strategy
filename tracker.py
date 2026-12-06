#!/usr/bin/env python3
"""Daily 50-day / 200-day moving average tracker.

What it does, in order:
  1. Reads watchlist.csv (id,ticker,name). "id" can be an ISIN or a Yahoo ticker.
     ISINs are looked up once on Yahoo Finance and remembered in isin_map.csv.
  2. Downloads about 2 years of adjusted daily closes per ticker (Yahoo Finance).
  3. Computes SMA20 / SMA50 / SMA200, % distance, above/below, days since last
     cross, golden/death crosses and a PHASE label per ticker.
  4. Writes a mobile-friendly webpage to docs/index.html.
  5. Emails the daily report, plus a second "proximity" email when any ticker is
     within +/-5% of its SMA50 or SMA200 (change with the NEAR_PCT setting).

Phase labels (stepwise buy / sell rules):
  Golden cross (bullmarkt)  price > SMA200 and price > SMA50 and SMA50 > SMA200  -> 2nd 50% buy
  Koopsignaal (vroeg)       price > SMA200 and price > SMA50, SMA50 still < SMA200  -> 1st 50% buy
  Fase 1: deelwinst nemen   price > SMA200 but price < SMA50
  Herstel: waarschuwing     price < SMA200 but price > SMA50
  Fase 2: wacht op 2e close price < SMA200 for only 1 close (SMA50 > SMA200)
  Fase 2: UITSTAPPEN        price < SMA200 for 2+ closes while SMA50 > SMA200
  Bearmarkt                 price below both, SMA50 < SMA200 (death cross done)

Run `python tracker.py --demo` to test with simulated prices (no internet, no email).
Run `python tracker.py --scan` to scan universe.csv (made by build_universe.py); add --demo to test offline.
Run `python tracker.py --scenarios` to see every phase label and action line (simulated, offline).
Run `python tracker.py --force` to send even when there is no new trading day.
"""
import argparse
import csv
import html
import os
import re
import smtplib
import ssl
import sys
import time
import zlib
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
WATCHLIST = ROOT / "watchlist.csv"
PAGE = ROOT / "docs" / "index.html"
TZ = ZoneInfo("Europe/Brussels")
RETRIES = 3
MAP = ROOT / "isin_map.csv"
UNIVERSE = ROOT / "universe.csv"        # big list for --scan (made by build_universe.py)
UMAP = ROOT / "universe_map.csv"        # ISIN -> Yahoo ticker cache for the universe
SCAN_PAGE = ROOT / "docs" / "scan.html"
SCAN_LIST = int(os.environ.get("SCAN_LIST") or 25)           # max lines per group in the scan email
MAX_LOOKUPS = int(os.environ.get("SCAN_MAX_LOOKUPS") or 150)  # new ISIN lookups per scan run
NEAR_PCT = float(os.environ.get("NEAR_PCT") or 5)  # proximity band, in percent
EXIT_CLOSES = int(os.environ.get("EXIT_CLOSES") or 2)  # closes below SMA200 before "UITSTAPPEN"
WINDOWS = (20, 50, 200)
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
# When one ISIN trades on several exchanges, prefer these Yahoo exchange codes (in order).
EU_PREF = ["AMS", "GER", "PAR", "BRU", "MIL", "FRA", "EBS", "LSE"]
US_PREF = ["NMS", "NYQ", "NGM", "NCM", "PCX", "ASE", "BTS"]
BAD_TYPES = {"INDEX", "CURRENCY", "FUTURE", "CRYPTOCURRENCY", "OPTION"}

# Fallback currency by exchange suffix, used only if Yahoo does not report one.
SUFFIX_CCY = {"": "USD", ".AS": "EUR", ".PA": "EUR", ".BR": "EUR", ".DE": "EUR",
              ".F": "EUR", ".MI": "EUR", ".MC": "EUR", ".L": "GBP", ".SW": "CHF"}


# ----------------------------------------------------------------- data ----
def load_watchlist():
    """Rows of id,ticker,name. Duplicate ids are ignored."""
    seen, out = set(), []
    with open(WATCHLIST, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            i = (r.get("id") or "").strip().upper()
            if i and i not in seen:
                seen.add(i)
                out.append({"id": i, "ticker": (r.get("ticker") or "").strip(),
                            "name": (r.get("name") or "").strip()})
    if not out:
        raise RuntimeError("watchlist.csv is empty")
    return out


def load_map():
    if not MAP.exists():
        return {}
    with open(MAP, newline="", encoding="utf-8") as f:
        return {r["isin"]: r for r in csv.DictReader(f)}


def save_map(cache):
    with open(MAP, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["isin", "ticker", "name", "exchange"])
        w.writeheader()
        w.writerows(cache.values())


def pick_listing(isin, quotes):
    """Choose one Yahoo listing for an ISIN, preferring EU exchanges (US exchanges for US ISINs)."""
    pref = US_PREF if isin.startswith("US") else EU_PREF
    ok = [q for q in quotes if q.get("symbol") and q.get("quoteType") not in BAD_TYPES]
    if not ok:
        raise ValueError("no Yahoo Finance listing found")
    best = min(ok, key=lambda q: pref.index(q["exchange"]) if q.get("exchange") in pref else 99)
    return best["symbol"], best.get("longname") or best.get("shortname") or "", best.get("exchange", "")


def resolve_isin(isin):
    import yfinance as yf
    last_error = None
    for attempt in range(RETRIES):
        try:
            return pick_listing(isin, yf.Search(isin, max_results=10).quotes)
        except ValueError:
            raise  # Yahoo answered, but has nothing: retrying will not help
        except Exception as e:
            last_error = e
            time.sleep(2 * 2 ** attempt)
    raise RuntimeError(str(last_error))


def fallback_ccy(ticker):
    suffix = ("." + ticker.split(".")[-1].upper()) if "." in ticker else ""
    return SUFFIX_CCY.get(suffix, "?")


def fetch(ticker):
    """Adjusted daily closes for one ticker, retried up to 3 times with backoff."""
    import yfinance as yf
    last_error = None
    for attempt in range(RETRIES):
        try:
            t = yf.Ticker(ticker)
            close = t.history(period="2y", auto_adjust=True)["Close"].dropna()
            if close.empty:
                raise ValueError("no data returned")
            close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
            try:
                ccy = t.fast_info.get("currency")
            except Exception:
                ccy = None
            return close, ccy or fallback_ccy(ticker)
        except Exception as e:  # network error, rate limit, unknown ticker...
            last_error = e
            time.sleep(2 * 2 ** attempt)  # waits 2s, 4s, 8s
    raise RuntimeError(f"{ticker}: {last_error}")


def demo_series(ticker):
    """Simulated prices so the layout can be tested offline."""
    if ticker in SCENARIOS:
        return SCENARIOS[ticker][0](), "EUR"
    h = zlib.crc32(ticker.encode())
    rng = np.random.default_rng(h)
    n = 120 if h % 9 == 0 else 500  # some short histories on purpose
    drift = rng.uniform(-0.0002, 0.0007)
    steps = rng.normal(drift, 0.011, n)
    dates = pd.bdate_range(end=datetime.now(timezone.utc).date(), periods=n)
    close = pd.Series(100 * rng.uniform(0.5, 4) * np.exp(np.cumsum(steps)), index=dates)
    if h % 5 == 0:  # force a fresh SMA50 cross for the demo
        s50 = close.rolling(50).mean()
        was_above = close.iloc[-2] > s50.iloc[-2]
        close.iloc[-1] = s50.iloc[-1] * (0.985 if was_above else 1.015)
    return close, "EUR"


# ------------------------------------------------------ demo scenarios ----
# `python tracker.py --scenarios` builds one fake ticker per phase, with a phase change on the
# last close, so every label and every action line can be checked offline.
def _dates(n):
    return pd.bdate_range(end=datetime.now(timezone.utc).date(), periods=n)


def _base(kind, n=400, seed=1):
    """Steady up- or downtrend with a little jitter. Up: SMA50 > SMA200. Down: SMA50 < SMA200."""
    rng = np.random.default_rng(seed)
    a, b = (np.log(100), np.log(220)) if kind == "up" else (np.log(220), np.log(100))
    return np.exp(np.linspace(a, b, n) + rng.normal(0, 0.004, n))


def _tune(arr, modes):
    """Set the last len(modes) closes relative to the SMA50/SMA200 crossing levels.
    A close is above an SMA exactly when it is above the mean of the previous n-1 closes."""
    k = len(modes)
    for j, mode in enumerate(modes):
        i = len(arr) - k + j
        t50, t200 = arr[:i][-49:].mean(), arr[:i][-199:].mean()
        lo, hi = min(t50, t200), max(t50, t200)
        arr[i] = {"above": hi * 1.02, "between": (lo + hi) / 2, "below": lo * 0.98}[mode]
    return pd.Series(arr, index=_dates(len(arr)))


def _scn_koop_vroeg():  # Herstel -> Koopsignaal (vroeg)
    return _tune(_base("down", seed=2), ["between", "above"])


def _scn_golden_cross():  # Koopsignaal (vroeg) -> Golden cross, on the day SMA50 crosses SMA200
    rng = np.random.default_rng(3)
    arr = np.exp(np.concatenate([np.linspace(np.log(200), np.log(100), 250),
                                 np.log(100) + np.cumsum(np.full(150, 0.009))]) + rng.normal(0, 0.003, 400))
    s = pd.Series(arr)
    up = (s.rolling(50).mean() > s.rolling(200).mean()).to_numpy()
    j = int(np.flatnonzero(up)[0])
    return pd.Series(arr[: j + 1], index=_dates(j + 1))


def _scn_fase1():  # Golden cross -> Fase 1: deelwinst nemen
    return _tune(_base("up", seed=4), ["above", "between"])


def _scn_fase2_wacht():  # Fase 1 -> Fase 2: wacht op 2e close
    return _tune(_base("up", seed=5), ["between", "below"])


def _scn_fase2_exit():  # wacht op 2e close -> UITSTAPPEN
    return _tune(_base("up", seed=6), ["between", "below", "below"])


def _scn_herstel():  # Bearmarkt -> Herstel: waarschuwing
    return _tune(_base("down", seed=7), ["below", "between"])


def _scn_bear():  # stays Bearmarkt, no change
    return _tune(_base("down", seed=8), ["below", "below"])


def _scn_short():  # too little history
    return pd.Series(_base("up", n=120, seed=9), index=_dates(120))


SCENARIOS = {
    "SCN_KOOP": (_scn_koop_vroeg, "Herstel -> Koopsignaal (vroeg)"),
    "SCN_GOLD": (_scn_golden_cross, "Koopsignaal -> Golden cross (dag 1)"),
    "SCN_FASE1": (_scn_fase1, "Golden cross -> Fase 1"),
    "SCN_WACHT": (_scn_fase2_wacht, "Fase 1 -> Fase 2 wacht"),
    "SCN_EXIT": (_scn_fase2_exit, "Fase 2 wacht -> UITSTAPPEN"),
    "SCN_HERSTEL": (_scn_herstel, "Bearmarkt -> Herstel"),
    "SCN_BEAR": (_scn_bear, "Bearmarkt (geen wijziging)"),
    "SCN_SHORT": (_scn_short, "Te weinig data"),
}


def scenario_entries():
    return [{"id": k, "ticker": k, "name": v[1]} for k, v in SCENARIOS.items()]


# ----------------------------------------------------------- calculation ----
def side_stats(close, sma):
    """Price versus one SMA. Returns None while the SMA does not exist yet."""
    valid = sma.dropna()
    if valid.empty:
        return None
    above = (close.loc[valid.index] > valid).to_numpy()
    now = above[-1]
    flips = np.flatnonzero(above != now)
    if len(flips):
        days, bounded = len(above) - 1 - int(flips[-1]), False
    else:  # never crossed inside the window: the real number is at least this
        days, bounded = len(above), True
    return {
        "sma": float(valid.iloc[-1]),
        "pct": (float(close.iloc[-1]) / float(valid.iloc[-1]) - 1) * 100,
        "above": bool(now),
        "days": days,
        "bounded": bounded,
        "changed": len(above) > 1 and bool(above[-2] != now),
    }


def phase(d50, d200):
    """Phase label from the stepwise buy/sell rules. Needs SMA50 and SMA200 stats."""
    if not d50 or not d200:
        return "Te weinig data voor SMA200"
    golden = d50["sma"] > d200["sma"]  # SMA50 above SMA200
    if d200["above"]:  # price above SMA200
        if d50["above"]:
            return "Golden cross (bullmarkt)" if golden else "Koopsignaal (vroeg)"
        return "Fase 1: deelwinst nemen"
    if d50["above"]:  # below SMA200 but above SMA50
        return "Herstel: waarschuwing"
    # price below both averages
    if not golden:
        return "Bearmarkt"
    if d200["days"] < EXIT_CLOSES:
        return "Fase 2: wacht op 2e close"
    return "Fase 2: UITSTAPPEN"


def analyze(ticker, name, close, ccy, isin=""):
    sma = {n: close.rolling(n).mean() for n in WINDOWS}
    both = pd.concat([sma[50], sma[200]], axis=1, keys=["a", "b"]).dropna()
    cross = None
    if len(both) >= 2:
        up = (both.a > both.b).to_numpy()
        if up[-1] != up[-2]:
            cross = "golden" if up[-1] else "death"
    # Days that SMA50 has been above SMA200 (1 = the day of the golden cross itself).
    gc = None
    if len(both) >= 1:
        up_all = (both.a > both.b).to_numpy()
        if up_all[-1]:
            flips = np.flatnonzero(~up_all)
            gc = (len(up_all) - 1 - int(flips[-1]), False) if len(flips) else (len(up_all), True)
    r = {"ticker": ticker, "name": name, "isin": isin, "ccy": ccy, "n": len(close),
         "date": close.index[-1].date(), "close": float(close.iloc[-1]), "cross": cross, "gc": gc}
    for n in WINDOWS:
        r[f"d{n}"] = side_stats(close, sma[n])
    r["phase"] = phase(r["d50"], r["d200"])
    # Phase as it was at the previous close, to detect label changes.
    prev = close.iloc[:-1]
    r["prev_phase"] = None
    if len(prev) >= 200:
        p50 = side_stats(prev, prev.rolling(50).mean())
        p200 = side_stats(prev, prev.rolling(200).mean())
        r["prev_phase"] = phase(p50, p200)
    return r


def events(r):
    """Things that changed since the previous trading day (fresh data only)."""
    out = []
    for key, label in (("d20", "SMA20"), ("d50", "SMA50"), ("d200", "SMA200")):
        s = r[key]
        if s and s["changed"]:
            out.append(f"{r['ticker']}: price crossed {'above' if s['above'] else 'below'} {label}")
    if r["cross"] == "golden":
        out.append(f"{r['ticker']}: golden cross (SMA50 crossed above SMA200)")
    elif r["cross"] == "death":
        out.append(f"{r['ticker']}: death cross (SMA50 crossed below SMA200)")
    return out


ACTIONS = {
    "Koopsignaal (vroeg)": "1e 50% van de positie kopen",
    "Golden cross (bullmarkt)": "2e 50% van de positie bijkopen",
    "Fase 1: deelwinst nemen": "deelwinst nemen (25-50%) of stop-loss aanscherpen",
    "Fase 2: UITSTAPPEN": "volledig uitstappen",
}


def phase_label(r):
    """Phase for display. The golden cross phase also shows how long it has been active."""
    if r["phase"] == "Golden cross (bullmarkt)" and r["gc"]:
        days, bounded = r["gc"]
        return f"{r['phase']} - {days}d{'+' if bounded else ''} sinds golden cross"
    return r["phase"]


def phase_change(r):
    """One line when the phase label differs from the previous close, else None."""
    if r["prev_phase"] and r["prev_phase"] != r["phase"]:
        line = f"{r['ticker']}: {r['prev_phase']} -> {r['phase']}"
        if r["phase"] in ACTIONS:
            line += f"  => {ACTIONS[r['phase']]}"
        return line
    return None


# ------------------------------------------------------------- rendering ----
def pct(s):
    return "n/a" if s is None else f"{s['pct']:+.1f}%"


def streak(s):
    if s is None:
        return ""
    return f"{'above' if s['above'] else 'below'} {s['days']}d{'+' if s['bounded'] else ''}"


def headline(ranked):
    with200 = [r for r in ranked if r["d200"]]
    bits = []
    if with200 and with200[0]["d200"]["pct"] > 0:
        bits.append(f"Most above SMA200: {with200[0]['ticker']} {pct(with200[0]['d200'])}")
    if with200 and with200[-1]["d200"]["pct"] < 0:
        bits.append(f"Most below SMA200: {with200[-1]['ticker']} {pct(with200[-1]['d200'])}")
    return ". ".join(bits) + ("." if bits else "")


def line_pcts(r):
    parts = []
    for n in WINDOWS:
        d = r[f"d{n}"]
        parts.append(f"{n}D {pct(d)}" + (f" ({streak(d)})" if n == 200 and d else ""))
    return " | ".join(parts)


def build_text(ranked, evs, phase_chg, problems, latest, page_url, new_listings):
    L = [f"SMA REPORT - closes of {latest:%a %d %b %Y}", ""]
    if headline(ranked):
        L += [headline(ranked), ""]
    L.append("CHANGES SINCE PREVIOUS CLOSE")
    L += [f"- {e}" for e in evs] or ["- No crossovers."]
    L += ["", "PHASE CHANGES SINCE PREVIOUS CLOSE"]
    L += [f"- {c}" for c in phase_chg] or ["- No phase changes."]
    L += ["", "RANKED BY DISTANCE FROM SMA200"]
    for i, r in enumerate(ranked, 1):
        stale = "" if r["date"] == latest else f"  (last close {r['date']})"
        L.append(f"{i}. {r['ticker']}  {r['close']:,.2f} {r['ccy']}  {r['name'][:28]}{stale}")
        L.append(f"   {line_pcts(r)}" + ("" if r["d200"] else f"  [SMA200 needs 200 closes, has {r['n']}]"))
        L.append(f"   Fase: {phase_label(r)}")
    if new_listings:
        L += ["", "NEW ISINs MATCHED TO A YAHOO LISTING (check these once)"] + [f"- {x}" for x in new_listings]
    if problems:
        L += ["", "DATA ISSUES"] + [f"- {p}" for p in problems]
    if page_url:
        L += ["", f"Full report: {page_url}"]
    L += ["", "Informational only. Price versus moving averages, not advice."]
    return "\n".join(L)


def near_rows(rows):
    """Tickers within +/-NEAR_PCT of their SMA50 or SMA200, nearest first."""
    hit = [r for r in rows if any(r[k] and abs(r[k]["pct"]) <= NEAR_PCT for k in ("d50", "d200"))]
    return sorted(hit, key=lambda r: min(abs(r[k]["pct"]) for k in ("d50", "d200") if r[k]))


def build_near_text(hits, latest, page_url):
    L = [f"SMA PROXIMITY - within +/-{NEAR_PCT:g}% of SMA50 or SMA200, closes of {latest:%a %d %b %Y}",
         "(* = inside the band)", ""]
    for i, r in enumerate(hits, 1):
        mark = lambda k: "*" if r[k] and abs(r[k]["pct"]) <= NEAR_PCT else ""
        L.append(f"{i}. {r['ticker']}  {r['close']:,.2f} {r['ccy']}  {r['name'][:28]}")
        L.append(f"   50D {pct(r['d50'])}{mark('d50')} ({streak(r['d50'])}) | "
                 f"200D {pct(r['d200'])}{mark('d200')} ({streak(r['d200'])})")
        L.append(f"   Fase: {phase_label(r)}")
    if page_url:
        L += ["", f"Full report: {page_url}"]
    L += ["", "Informational only. Price versus moving averages, not advice."]
    return "\n".join(L)


CSS = """body{margin:0;background:#f3f5f8;color:#16202c;font:15px/1.45 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
.w{max-width:680px;margin:0 auto;padding:16px}h1{font-size:20px;margin:0 0 2px}h2{font-size:15px;margin:20px 0 6px}
.m{color:#5b6b7c;font-size:11px;font-weight:400}table{border-collapse:collapse;width:100%;background:#fff}
th,td{padding:7px 4px;border-bottom:1px solid #dde3ea;text-align:right;font-size:13px;vertical-align:top}
th{font-size:11px;color:#5b6b7c}th:first-child,td:first-child{text-align:left}.p{color:#13795b}.n{color:#b3382c}
.hit{background:#fff3c4}.ph{font-size:11px;font-weight:600}ul{margin:0;padding-left:20px}
@media(prefers-color-scheme:dark){body{background:#0f1722;color:#e6edf5}table{background:#17212f}th,td{border-color:#2b394b}.m,th{color:#93a2b5}.p{color:#4cc79d}.n{color:#f0867a}.hit{background:#4a3d12}}"""


def td(s, near=None):
    if s is None:
        return '<td><span class="m">n/a</span></td>'
    cls = "p" if s["pct"] >= 0 else "n"
    hit = ' class="hit"' if near is not None and abs(s["pct"]) <= near else ""
    return f'<td{hit}><b class="{cls}">{pct(s)}</b><div class="m">{streak(s)}</div></td>'


def build_html(title, ranked, evs, phase_chg, problems, latest, page_url, stamp,
               new_listings=(), near=None, intro=""):
    """One builder for the webpage, the daily email and the proximity email."""
    e = html.escape
    body = [f'<h1>{e(title)}</h1><div class="m">Closes of {latest:%A %d %B %Y}. Built {stamp}.</div>']
    if intro:
        body.append(f"<p>{e(intro)}</p>")
    if evs is not None:
        body.append("<h2>Changes since previous close</h2><ul>" +
                    ("".join(f"<li>{e(x)}</li>" for x in evs) or "<li>No crossovers.</li>") + "</ul>")
    if phase_chg is not None:
        body.append("<h2>Phase changes since previous close</h2><ul>" +
                    ("".join(f"<li>{e(x)}</li>" for x in phase_chg) or "<li>No phase changes.</li>") + "</ul>")
    trs = []
    for r in ranked:
        stale = "" if r["date"] == latest else f" - last close {r['date']}"
        sub = " · ".join(f"SMA{n} {r['d%d' % n]['sma']:,.2f}" for n in WINDOWS if r["d%d" % n])
        short = "" if r["d200"] else f" SMA200 needs 200 closes, has {r['n']}."
        trs.append(f'<tr><td><b>{e(r["ticker"])}</b><div class="m">{e(r["name"][:34])} ({e(r["ccy"])}){e(stale)}</div>'
                   f'<div class="ph">{e(phase_label(r))}</div>'
                   f'<div class="m">{sub}{short}</div></td><td>{r["close"]:,.2f}</td>'
                   + "".join(td(r[f"d{n}"], near) for n in WINDOWS) + "</tr>")
    body.append("<h2>" + ("Within the band, nearest first" if near is not None else "Ranked by distance from SMA200") +
                "</h2><table><tr><th>Ticker</th><th>Close</th><th>20D</th><th>50D</th><th>200D</th></tr>"
                + "".join(trs) + "</table>")
    if new_listings:
        body.append("<h2>New ISINs matched to a Yahoo listing</h2><ul>" +
                    "".join(f"<li>{e(x)}</li>" for x in new_listings) + "</ul>")
    if problems:
        body.append("<h2>Data issues</h2><ul>" + "".join(f"<li>{e(p)}</li>" for p in problems) + "</ul>")
    if page_url:
        body.append(f'<p><a href="{e(page_url)}">Open the webpage version</a></p>')
    body.append('<p class="m">Informational only. Price versus moving averages, not advice. '
                'A + after the days means no cross inside the 2-year window.</p>')
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{e(title)}</title><style>{CSS}</style></head><body><div class="w">'
            + "".join(body) + "</div></body></html>")


# -------------------------------------------------------------- delivery ----
def send_email(subject, text, html_body=None):
    host, user = os.environ["SMTP_HOST"], os.environ["SMTP_USER"]
    port = int(os.environ.get("SMTP_PORT") or 465)
    msg = EmailMessage()
    msg["Subject"], msg["From"] = subject, os.environ.get("EMAIL_FROM") or user
    msg["To"] = os.environ["EMAIL_TO"]
    msg.set_content(text)
    if html_body:
        msg.add_alternative(html_body, subtype="html")
    last_error = None
    for attempt in range(RETRIES):
        try:
            ctx = ssl.create_default_context()
            if port == 465:
                with smtplib.SMTP_SSL(host, port, context=ctx, timeout=30) as s:
                    s.login(user, os.environ["SMTP_PASSWORD"])
                    s.send_message(msg)
            else:
                with smtplib.SMTP(host, port, timeout=30) as s:
                    s.starttls(context=ctx)
                    s.login(user, os.environ["SMTP_PASSWORD"])
                    s.send_message(msg)
            return
        except Exception as e:
            last_error = e
            time.sleep(2 * 2 ** attempt)
    raise RuntimeError(f"email failed: {last_error}")


# ------------------------------------------------------------------ scan ----
# `python tracker.py --scan` runs the big universe (universe.csv, ~3,600 shares) and reports
# only the signals that appeared on the last close. Your own watchlist keeps its full report.
SCAN_GROUPS = list(ACTIONS) + ["Death cross", "Golden cross (prijs onder SMA50)"]


def load_universe():
    if not UNIVERSE.exists():
        raise RuntimeError("universe.csv not found. Run build_universe.py first.")
    seen, out = set(), []
    with open(UNIVERSE, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            i = (r.get("id") or "").strip().upper()
            if i and i not in seen:
                seen.add(i)
                out.append({"id": i, "ticker": (r.get("ticker") or "").strip(),
                            "name": (r.get("name") or "").strip()})
    if not out:
        raise RuntimeError("universe.csv is empty")
    return out


def load_umap():
    if not UMAP.exists():
        return {}
    with open(UMAP, newline="", encoding="utf-8") as f:
        return {r["isin"]: r["ticker"] for r in csv.DictReader(f)}


def save_umap(umap):
    with open(UMAP, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["isin", "ticker"])
        w.writerows(sorted(umap.items()))


def fetch_batch(tickers, size=100):
    """Adjusted closes for many tickers at once (one request per `size` tickers)."""
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), size):
        chunk = tickers[i:i + size]
        df = None
        for attempt in range(RETRIES):
            try:
                df = yf.download(chunk, period="2y", auto_adjust=True, group_by="ticker",
                                 threads=True, progress=False)
                break
            except Exception:
                time.sleep(2 * 2 ** attempt)
        if df is None or df.empty:
            continue
        for t in chunk:
            try:
                c = df[t]["Close"]
            except KeyError:
                try:
                    c = df["Close"] if len(chunk) == 1 else None
                except KeyError:
                    c = None
            if c is None:
                continue
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c = c.dropna()
            if c.empty:
                continue
            c.index = pd.DatetimeIndex(c.index).tz_localize(None).normalize()
            out[t] = c
        time.sleep(1)
    return out


def scan_groups(r):
    """Which scan groups a row belongs to today (empty = nothing to report)."""
    g = []
    if r["prev_phase"] and r["prev_phase"] != r["phase"] and r["phase"] in ACTIONS:
        g.append(r["phase"])
    if r["cross"] == "death":
        g.append("Death cross")
    elif r["cross"] == "golden" and r["phase"] != "Golden cross (bullmarkt)":
        g.append("Golden cross (prijs onder SMA50)")
    return g


def sibling_url(page_url, name):
    if not page_url:
        return ""
    base = page_url.rsplit("/", 1)[0] + "/" if page_url.endswith(".html") else page_url.rstrip("/") + "/"
    return base + name


def build_scan_text(by_group, latest, n_uni, n_data, n_hits, scan_url, missing):
    L = [f"SMA SCAN - closes of {latest:%a %d %b %Y}",
         f"{n_data} of {n_uni} tickers had data. {n_hits} signal{'s' if n_hits != 1 else ''}.", ""]
    for g in SCAN_GROUPS:
        items = by_group.get(g, [])
        if not items:
            continue
        L.append(f"{g.upper()}" + (f" - {ACTIONS[g]}" if g in ACTIONS else "") + f" ({len(items)})")
        for r in items[:SCAN_LIST]:
            L.append(f"- {r['ticker']}  {r['close']:,.2f} {r['ccy']}  {r['name'][:30]}  "
                     f"50D {pct(r['d50'])} | 200D {pct(r['d200'])}")
        if len(items) > SCAN_LIST:
            L.append(f"  ... +{len(items) - SCAN_LIST} more, see the webpage")
        L.append("")
    if missing:
        L.append(f"{len(missing)} tickers without data (e.g. {', '.join(missing[:6])}).")
    if scan_url:
        L += ["", f"Full scan: {scan_url}"]
    L += ["", "Informational only. Price versus moving averages, not advice."]
    return "\n".join(L)


def run_scan(args):
    uni = load_universe()
    umap = {} if args.demo else load_umap()

    def initial(e):
        if args.demo:
            return e["ticker"] or e["id"]
        if e["ticker"]:
            return e["ticker"]
        if not ISIN_RE.match(e["id"]):
            return e["id"]  # the id is itself a ticker
        t = umap.get(e["id"], "")
        return "" if t == "-" else t

    sym = {e["id"]: initial(e) for e in uni}
    wanted = sorted({s for s in sym.values() if s})
    print(f"Scanning {len(wanted)} tickers...")
    series = {s: demo_series(s)[0] for s in wanted} if args.demo else fetch_batch(wanted)

    if not args.demo:  # ISIN fallback for rows whose ticker is empty or returned nothing
        todo = [e for e in uni if ISIN_RE.match(e["id"]) and e["id"] not in umap
                and sym[e["id"]] not in series][:MAX_LOOKUPS]
        for e in todo:
            try:
                umap[e["id"]] = resolve_isin(e["id"])[0]
            except Exception:
                umap[e["id"]] = "-"  # remembered, so it is not retried every day
            time.sleep(0.3)
        new = {e["id"]: umap[e["id"]] for e in todo if umap[e["id"]] != "-"}
        if new:
            series.update(fetch_batch(sorted(set(new.values()) - set(series))))
            sym.update(new)
        if todo:
            save_umap(umap)
            print(f"Looked up {len(todo)} ISINs ({len(new)} found).")

    rows, missing, seen = [], [], set()
    for e in uni:
        s = sym[e["id"]]
        close = series.get(s)
        if close is None or len(close) < 2:
            missing.append(e["id"])
            continue
        if s in seen:
            continue
        seen.add(s)
        rows.append(analyze(s, e["name"], close, "EUR" if args.demo else fallback_ccy(s),
                            e["id"] if ISIN_RE.match(e["id"]) else ""))
    if not rows:
        raise RuntimeError("Scan found no data for any ticker.")

    latest = max(r["date"] for r in rows)
    if not (args.force or args.demo) and latest < datetime.now(timezone.utc).date():
        print(f"No new trading day (latest close {latest}). Nothing sent.")
        return

    by_group = {}
    for r in rows:
        if r["date"] == latest:
            for g in scan_groups(r):
                by_group.setdefault(g, []).append(r)
    for g in by_group:
        by_group[g].sort(key=lambda r: r["d200"]["pct"] if r["d200"] else -1e9, reverse=True)
    hits = []
    for g in SCAN_GROUPS:
        for r in by_group.get(g, []):
            if r not in hits:
                hits.append(r)
    n_hits = sum(len(v) for v in by_group.values())

    page_url = os.environ.get("PAGE_URL", "")
    scan_url = sibling_url(page_url, "scan.html")
    stamp = datetime.now(TZ).strftime("%d %b %Y %H:%M %Z")
    problems = ([f"{len(missing)} tickers without data (e.g. {', '.join(missing[:8])})"] if missing else [])
    evs = [x for r in hits for x in events(r) if "golden cross" in x or "death cross" in x]
    chg = [phase_change(r) for r in hits if r["phase"] in ACTIONS and phase_change(r)]
    intro = f"{len(rows)} of {len(uni)} tickers scanned, {n_hits} signal{'s' if n_hits != 1 else ''}."

    out = ROOT / "demo_scan.html" if args.demo else SCAN_PAGE
    out.parent.mkdir(exist_ok=True)
    out.write_text(build_html("SMA scan", hits, evs, chg, problems, latest, scan_url, stamp, intro=intro),
                   encoding="utf-8")

    text = build_scan_text(by_group, latest, len(uni), len(rows), n_hits, scan_url, missing)
    counts = ", ".join(f"{len(by_group[g])} {g.split(' (')[0].lower()}" for g in SCAN_GROUPS if g in by_group)
    subject = f"SMA scan {latest:%a %d %b}: {n_hits} signal{'s' if n_hits != 1 else ''}" + (f" ({counts})" if counts else "")
    if args.demo:
        print(f"Subject: {subject}\n\n{text}")
        return
    if n_hits:  # no signals: stay silent, the page is still updated
        email_html = build_html("SMA scan", hits[:100], evs, chg, problems, latest, scan_url, stamp, intro=intro)
        send_email(subject, text, email_html)
        print("Scan sent:", subject)
    else:
        print("Scan done, no signals. No email sent.")


# ------------------------------------------------------------------ main ----
def to_symbol(entry, cache, demo, new_listings):
    """Turn a watchlist row into (yahoo_symbol, display_name)."""
    if entry["ticker"]:
        return entry["ticker"], entry["name"]
    i = entry["id"]
    if not ISIN_RE.match(i):
        return i, entry["name"]  # already a ticker such as GOOGL or UCB.BR
    if demo:
        return i, entry["name"] or i
    if i not in cache:
        sym, name, exch = resolve_isin(i)
        cache[i] = {"isin": i, "ticker": sym, "name": name, "exchange": exch}
        new_listings.append(f"{i} -> {sym} ({name or 'no name'}, {exch})")
    c = cache[i]
    return c["ticker"], entry["name"] or c["name"]


def run(args):
    if args.scan:
        return run_scan(args)
    cache = {} if args.demo else load_map()
    rows, problems, new_listings = [], [], []
    for entry in (scenario_entries() if args.scenarios else load_watchlist()):
        try:
            sym, name = to_symbol(entry, cache, args.demo, new_listings)
            close, ccy = demo_series(sym) if args.demo else fetch(sym)
            rows.append(analyze(sym, name, close, ccy, entry["id"] if ISIN_RE.match(entry["id"]) else ""))
            if not args.demo:
                time.sleep(0.3)  # be gentle with Yahoo
        except Exception as e:
            problems.append(f"{entry['id']}: {e}")
    if not args.demo:
        save_map(cache)
    if not rows:
        raise RuntimeError("No data for any ticker. " + "; ".join(problems[:5]))

    latest = max(r["date"] for r in rows)
    # Weekend or market holiday everywhere: nothing new, so stay silent.
    if not (args.force or args.demo) and latest < datetime.now(timezone.utc).date():
        print(f"No new trading day (latest close {latest}). Nothing sent.")
        return

    evs, phase_chg = [], []
    for r in rows:
        if r["date"] == latest:  # only report changes for tickers that traded today
            evs += events(r)
            c = phase_change(r)
            if c:
                phase_chg.append(c)
    ranked = sorted(rows, key=lambda r: r["d200"]["pct"] if r["d200"] else -1e9, reverse=True)
    page_url = os.environ.get("PAGE_URL", "")
    stamp = datetime.now(TZ).strftime("%d %b %Y %H:%M %Z")

    page = build_html("SMA report", ranked, evs, phase_chg, problems, latest, page_url, stamp, new_listings)
    out = ROOT / "demo_report.html" if args.demo else PAGE
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")

    text = build_text(ranked, evs, phase_chg, problems, latest, page_url, new_listings)
    n200 = [r for r in rows if r["d200"]]
    subject = (f"SMA report {latest:%a %d %b}: {sum(r['d200']['above'] for r in n200)} of {len(n200)} "
               f"above SMA200, {len(evs)} change{'s' if len(evs) != 1 else ''}, "
               f"{len(phase_chg)} phase change{'s' if len(phase_chg) != 1 else ''}")

    hits = near_rows(rows)
    near_subject = f"SMA proximity {latest:%a %d %b}: {len(hits)} within {NEAR_PCT:g}% of SMA50/200"
    near_text = build_near_text(hits, latest, page_url) if hits else ""
    near_intro = f"{len(hits)} tickers within {NEAR_PCT:g}% of their SMA50 or SMA200 (highlighted)."
    if args.demo:
        print(f"Subject: {subject}\n\n{text}")
        if hits:
            (ROOT / "demo_near.html").write_text(build_html(
                "SMA proximity alert", hits, None, None, [], latest, page_url, stamp,
                near=NEAR_PCT, intro=near_intro), encoding="utf-8")
            print(f"\n----- SECOND EMAIL -----\nSubject: {near_subject}\n\n{near_text}")
        return
    send_email(subject, text, page)
    print("Report sent:", subject)
    if hits:  # second email: only when something is inside the band
        send_email(near_subject, near_text, build_html(
            "SMA proximity alert", hits, None, None, [], latest, page_url, stamp,
            near=NEAR_PCT, intro=near_intro))
        print("Proximity email sent:", near_subject)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="send even without a new trading day")
    ap.add_argument("--demo", action="store_true", help="simulated data, no internet, no email")
    ap.add_argument("--scan", action="store_true",
                    help="scan universe.csv (Russell 3000 + STOXX 600) and report only new signals")
    ap.add_argument("--scenarios", action="store_true",
                    help="demo with one fake ticker per phase (implies --demo)")
    args = ap.parse_args()
    args.demo = args.demo or args.scenarios
    try:
        run(args)
    except Exception as e:
        print("FAILED:", e, file=sys.stderr)
        if not args.demo:
            try:
                send_email("SMA tracker FAILED",
                           f"The daily SMA report could not be built.\n\nReason: {e}\n\n"
                           "Check the run log under the Actions tab in GitHub.")
            except Exception as e2:
                print("Could not send failure alert:", e2, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
