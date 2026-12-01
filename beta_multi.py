"""Multi-Stock Beta mode.

Flow:  1 Choose companies (search NSE / BSE master lists by name or ticker)
       2 Review the selection, set each company's benchmark, remove rows
       3 Calculate -> beta summary on screen + detailed formula-driven Excel workbook

Pure beta only. Rendered from beta.py via render().
"""
import io
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy import stats as sps

# ======================================================================================
# Configuration
# ======================================================================================
BENCHMARKS = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "NIFTY NEXT 50": "^NSMIDCP",
    "NIFTY 100": "^CNX100",
    "NIFTY 500": "^CRSLDX",
    "NIFTY MIDCAP 100": "^CNXMIDCAP",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY IT": "^CNXIT",
    "NIFTY FMCG": "^CNXFMCG",
    "NIFTY PHARMA": "^CNXPHARMA",
    "NIFTY AUTO": "^CNXAUTO",
    "NIFTY METAL": "^CNXMETAL",
    "NIFTY ENERGY": "^CNXENERGY",
    "NIFTY REALTY": "^CNXREALTY",
    "NIFTY INFRA": "^CNXINFRA",
    "S&P 500": "^GSPC",
}
DEFAULT_LABEL = "Default"
CUSTOM_LABEL = "Custom"
FREQ_MAP = {"Daily": "1d", "Weekly": "1wk", "Monthly": "1mo"}
MIN_OBS = 12        # fewer returns than this -> beta not computed
LOW_OBS = 30        # fewer than this -> flagged "Low observations"
STALE_PCT = 0.25    # share of exactly-zero returns at/above this -> flagged illiquid
SEL_COLS = ["Remove", "Company", "Exchange", "Yahoo Ticker", "Benchmark", "Custom Benchmark"]
UNIVERSE_FILES = [
    ("NSE_Tickers_List.csv", "NSE Ticker", "NSE", ".NS"),
    ("BSE_Codes_List.csv", "BSE Code", "BSE", ".BO"),
]


# ======================================================================================
# Company universe (from the bundled CSVs)
# ======================================================================================
@st.cache_data(show_spinner=False)
def load_universe():
    base = os.path.dirname(os.path.abspath(__file__))
    frames = []
    for fname, code_col, exch, suffix in UNIVERSE_FILES:
        path = os.path.join(base, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).rename(columns={code_col: "Code"})
        df["Code"] = df["Code"].str.strip().str.upper()
        df["Name"] = df["Name"].str.strip()
        df = df.dropna(subset=["Code", "Name"]).drop_duplicates("Code")
        df["Exchange"] = exch
        df["Yahoo Ticker"] = df["Code"] + suffix
        df["Label"] = df["Name"] + "  ·  " + df["Code"]
        frames.append(df[["Exchange", "Code", "Name", "Yahoo Ticker", "Label"]])
    if not frames:
        return pd.DataFrame(columns=["Exchange", "Code", "Name", "Yahoo Ticker", "Label"])
    return pd.concat(frames, ignore_index=True)


def empty_selection():
    return pd.DataFrame({
        "Remove": pd.Series(dtype=bool), "Company": pd.Series(dtype=str),
        "Exchange": pd.Series(dtype=str), "Yahoo Ticker": pd.Series(dtype=str),
        "Benchmark": pd.Series(dtype=str), "Custom Benchmark": pd.Series(dtype=str),
    })[SEL_COLS]


def add_rows(base, new_rows):
    """Appends rows whose Yahoo Ticker is not already selected. Returns (df, n_added, n_skipped)."""
    have = set(base["Yahoo Ticker"].astype(str))
    fresh = [r for r in new_rows if r["Yahoo Ticker"] not in have]
    # also de-duplicate inside new_rows
    seen, uniq = set(), []
    for r in fresh:
        if r["Yahoo Ticker"] not in seen:
            seen.add(r["Yahoo Ticker"])
            uniq.append(r)
    if uniq:
        add = pd.DataFrame([{
            "Remove": False, "Company": r["Company"], "Exchange": r["Exchange"],
            "Yahoo Ticker": r["Yahoo Ticker"], "Benchmark": DEFAULT_LABEL, "Custom Benchmark": "",
        } for r in uniq])[SEL_COLS]
        base = pd.concat([base, add], ignore_index=True)
    return base, len(uniq), len(new_rows) - len(uniq)


def normalize_manual_ticker(raw):
    t = str(raw).strip().upper()
    if t.startswith("^") or "." in t or "=" in t:
        return t
    return f"{t}.BO" if t.isdigit() else f"{t}.NS"


def resolve_benchmark(choice, custom, default_name):
    """(display name, Yahoo ticker) or None if unresolvable."""
    choice = "" if choice is None else str(choice).strip()
    if choice in ("", "nan", "None", DEFAULT_LABEL):
        choice = default_name
    if choice == CUSTOM_LABEL:
        c = "" if custom is None else str(custom).strip().upper()
        return None if c in ("", "NAN", "NONE") else (c, c)
    return (choice, BENCHMARKS[choice]) if choice in BENCHMARKS else None


# ======================================================================================
# Data
# ======================================================================================
def _extract_close(raw, sym, n_symbols):
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if sym not in raw.columns.get_level_values(0):
                return None
            s = raw[sym]["Close"]
        else:
            if n_symbols != 1:
                return None
            s = raw["Close"]
        s = s.dropna()
        if s.empty:
            return None
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_closes(symbols, start, end, interval):
    """Adjusted-close series per symbol (splits/dividends adjusted). Symbols with no data are absent."""
    out, symbols = {}, list(symbols)
    for i in range(0, len(symbols), 100):
        chunk = symbols[i:i + 100]
        try:
            raw = yf.download(chunk, start=start, end=end, interval=interval, group_by="ticker",
                              auto_adjust=True, threads=True, progress=False)
        except Exception:
            continue
        if raw is None or raw.empty:
            continue
        for sym in chunk:
            s = _extract_close(raw, sym, len(chunk))
            if s is not None:
                out[sym] = s
    return out


def align_prices(stock, bench, interval):
    """Inner-join on common dates FIRST, then returns are taken on the joined series so that a
    missing day in either series never produces mismatched return windows. The still-forming
    current bar (partial day / week / month) is dropped so it cannot distort the last return."""
    df = pd.concat([stock, bench], axis=1, join="inner").dropna()
    df.columns = ["Stock", "Bench"]
    if df.empty:
        return df
    last = df.index[-1]
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now_ist.tz_localize(None).normalize()
    partial = False
    if interval == "1d":
        partial = last == today and now_ist.hour * 60 + now_ist.minute < 15 * 60 + 45
    elif interval == "1wk":
        partial = last.to_period("W-SUN") == today.to_period("W-SUN") and today.weekday() < 5
    elif interval == "1mo":
        partial = last.to_period("M") == today.to_period("M")
    return df.iloc[:-1] if partial else df


# ======================================================================================
# Beta statistics (Python mirror of the Excel formulas)
# ======================================================================================
def compute_beta_stats(prices):
    ret = prices.pct_change().dropna()
    y, x = ret["Stock"].to_numpy(), ret["Bench"].to_numpy()
    n = len(y)
    if n < MIN_OBS:
        return None
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    syy = ((y - ym) ** 2).sum()
    sxy = ((x - xm) * (y - ym)).sum()
    if sxx == 0 or syy == 0:
        return None
    beta = sxy / sxx
    alpha = ym - beta * xm
    sse = ((y - (alpha + beta * x)) ** 2).sum()
    se = np.sqrt(sse / (n - 2) / sxx)
    tcrit = sps.t.ppf(0.975, n - 2)
    return {
        "Start": prices.index[0].date(), "End": prices.index[-1].date(), "Obs": n,
        "Beta": beta, "Adj Beta": 0.67 * beta + 0.33, "Alpha": alpha,
        "R2": sxy ** 2 / (sxx * syy), "Corr": sxy / np.sqrt(sxx * syy),
        "SE": se, "t": beta / se, "CI Low": beta - tcrit * se, "CI High": beta + tcrit * se,
        "Zero %": float((y == 0).mean()),
    }


def status_text(s):
    flags = []
    if s["Obs"] < LOW_OBS:
        flags.append(f"Low observations (<{LOW_OBS})")
    if s["Zero %"] >= STALE_PCT:
        flags.append("Illiquid: stale prices, beta may be understated")
    return "OK" if not flags else ". ".join(flags)


def run_analysis(table, interval, start, end, default_name):
    jobs, seen = [], set()
    for _, row in table.iterrows():
        sym = str(row["Yahoo Ticker"]).strip()
        bench = resolve_benchmark(row.get("Benchmark"), row.get("Custom Benchmark"), default_name)
        base = {"company": row["Company"], "ticker": sym, "prices": None, "stats": None}
        if bench is None:
            jobs.append({**base, "bench_name": "—", "bench_ticker": "—",
                         "status": "Benchmark not set (Custom chosen without a ticker)"})
            continue
        if (sym, bench[1]) in seen:
            continue
        seen.add((sym, bench[1]))
        jobs.append({**base, "bench_name": bench[0], "bench_ticker": bench[1], "status": "OK"})

    live = [j for j in jobs if j["status"] == "OK"]
    wanted = sorted({j["ticker"] for j in live} | {j["bench_ticker"] for j in live})
    closes = fetch_closes(tuple(wanted), start, end, interval) if wanted else {}
    missing = [s for s in wanted if s not in closes]
    if missing:   # one retry pass for anything the batch dropped
        closes.update(fetch_closes(tuple(missing), start, end, interval))

    for j in live:
        if j["ticker"] not in closes:
            j["status"] = "No price data returned for this ticker"
        elif j["bench_ticker"] not in closes:
            j["status"] = "No price data returned for the benchmark"
        else:
            p = align_prices(closes[j["ticker"]], closes[j["bench_ticker"]], interval)
            stats = compute_beta_stats(p) if len(p) > 1 else None
            if stats is None:
                j["status"] = f"Too few overlapping observations (need at least {MIN_OBS} returns)"
            else:
                j["prices"], j["stats"], j["status"] = p, stats, status_text(stats)
    return jobs


# ======================================================================================
# Excel workbook: all statistics are live formulas over the price data
# ======================================================================================
BLOCK_W = 6
STAT_KEYS = ["start", "end", "obs", "beta", "check", "adj", "alpha", "r2", "corr", "se", "t",
             "cil", "cih", "zero"]
STAT_FIRST = 6
ROW = {k: STAT_FIRST + i for i, k in enumerate(STAT_KEYS)}
HDR_ROW = STAT_FIRST + len(STAT_KEYS) + 1
FIRST_ROW = HDR_ROW + 1

HEAD_FILL = PatternFill("solid", fgColor="1F3864")
LABEL_FILL = PatternFill("solid", fgColor="D9E1F2")
BETA_FILL = PatternFill("solid", fgColor="FFF2CC")
WHITE_BOLD = Font(bold=True, color="FFFFFF")
BLUE = Font(color="0000FF")
BOLD = Font(bold=True)


def build_workbook(results, freq_label, start, end, default_name):
    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws = wb.create_sheet("Beta_Calc")
    placed, k = [], 0
    for res in results:
        if res["prices"] is None:
            placed.append((res, None))
            continue
        c0 = 1 + k * BLOCK_W
        k += 1
        placed.append((res, c0))
        _write_block(ws, c0, res, freq_label)
    _write_summary(ws_sum, placed, freq_label, start, end, default_name)
    wb.calculation.fullCalcOnLoad = True
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _write_block(ws, c0, res, freq_label):
    L = lambda off: get_column_letter(c0 + off)
    D, SP, BP, SR, BR = L(0), L(1), L(2), L(3), L(4)
    p = res["prices"]
    last = FIRST_ROW + len(p) - 1
    y = f"{SR}{FIRST_ROW + 1}:{SR}{last}"
    x = f"{BR}{FIRST_ROW + 1}:{BR}{last}"
    ref = lambda key: f"{SP}{ROW[key]}"

    facts = [("Company", res["company"]), ("Ticker", res["ticker"]), ("Benchmark", res["bench_name"]),
             ("Benchmark Ticker", res["bench_ticker"]), ("Frequency / Prices", f"{freq_label} / Adj. close")]
    for i, (lab, val) in enumerate(facts, start=1):
        a = ws.cell(i, c0, lab)
        a.font, a.fill = BOLD, LABEL_FILL
        ws.cell(i, c0 + 1, val).font = BLUE

    spec = {
        "start": ("Start Date", f"=MIN({D}{FIRST_ROW}:{D}{last})", "dd-mmm-yyyy"),
        "end": ("End Date", f"=MAX({D}{FIRST_ROW}:{D}{last})", "dd-mmm-yyyy"),
        "obs": ("Observations (returns)", f"=COUNT({y})", "0"),
        "beta": ("BETA = SLOPE(stock, bench)", f"=SLOPE({y},{x})", "0.0000"),
        "check": ("Beta check = Corr × σs / σm", f"=CORREL({y},{x})*STDEV({y})/STDEV({x})", "0.0000"),
        "adj": ("Adjusted Beta (Blume)", f"=0.67*{ref('beta')}+0.33", "0.0000"),
        "alpha": ("Alpha (per period)", f"=INTERCEPT({y},{x})", "0.0000%"),
        "r2": ("R-squared", f"=RSQ({y},{x})", "0.0000"),
        "corr": ("Correlation", f"=CORREL({y},{x})", "0.0000"),
        "se": ("Std Error of Beta", f"=STEYX({y},{x})/SQRT(DEVSQ({x}))", "0.0000"),
        "t": ("t-stat", f"={ref('beta')}/{ref('se')}", "0.00"),
        "cil": ("95% CI Lower", f"={ref('beta')}-TINV(0.05,{ref('obs')}-2)*{ref('se')}", "0.0000"),
        "cih": ("95% CI Upper", f"={ref('beta')}+TINV(0.05,{ref('obs')}-2)*{ref('se')}", "0.0000"),
        "zero": ("Zero-return days %", f"=COUNTIF({y},0)/COUNT({y})", "0.0%"),
    }
    for key in STAT_KEYS:
        lab, f, fmt = spec[key]
        r = ROW[key]
        a = ws.cell(r, c0, lab)
        a.font, a.fill = BOLD, LABEL_FILL
        b = ws.cell(r, c0 + 1, f)
        b.number_format = fmt
        b.alignment = Alignment(horizontal="right")
        if key == "beta":
            a.fill = b.fill = BETA_FILL
            b.font = BOLD

    for off, h in enumerate(["Date", "Stock Price", "Benchmark Price", "Stock Return", "Benchmark Return"]):
        c = ws.cell(HDR_ROW, c0 + off, h)
        c.font, c.fill = WHITE_BOLD, HEAD_FILL
        c.alignment = Alignment(horizontal="center")

    for k, (dt, row) in enumerate(p.iterrows()):
        r = FIRST_ROW + k
        d = ws.cell(r, c0, dt.to_pydatetime())
        d.number_format, d.font = "dd-mmm-yyyy", BLUE
        s = ws.cell(r, c0 + 1, float(row["Stock"]))
        b = ws.cell(r, c0 + 2, float(row["Bench"]))
        s.number_format = b.number_format = "#,##0.00"
        s.font = b.font = BLUE
        if k > 0:
            ws.cell(r, c0 + 3, f"={SP}{r}/{SP}{r - 1}-1").number_format = "0.00%"
            ws.cell(r, c0 + 4, f"={BP}{r}/{BP}{r - 1}-1").number_format = "0.00%"

    ws.column_dimensions[D].width = 30
    for off in (1, 2, 3, 4):
        ws.column_dimensions[L(off)].width = 17
    ws.column_dimensions[L(5)].width = 3


def _write_summary(ws, placed, freq_label, start, end, default_name):
    ws["A1"] = "Beta Summary"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = (f"Frequency: {freq_label}  |  Window requested: {start} to {end}  |  "
                f"Default benchmark: {default_name}  |  Adjusted close, simple returns  |  "
                f"Blue = input data, black = formula")
    heads = ["#", "Company", "Ticker", "Benchmark", "Benchmark Ticker", "Start Date", "End Date",
             "Observations", "Beta", "Adjusted Beta (Blume)", "Alpha (per period)", "R-squared",
             "Correlation", "Std Error", "t-stat", "95% CI Lower", "95% CI Upper",
             "Zero-return days %", "Status"]
    HR = 4
    for i, h in enumerate(heads, start=1):
        c = ws.cell(HR, i, h)
        c.font, c.fill = WHITE_BOLD, HEAD_FILL
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[HR].height = 32

    link = {6: ("start", "dd-mmm-yyyy"), 7: ("end", "dd-mmm-yyyy"), 8: ("obs", "0"),
            9: ("beta", "0.0000"), 10: ("adj", "0.0000"), 11: ("alpha", "0.0000%"),
            12: ("r2", "0.0000"), 13: ("corr", "0.0000"), 14: ("se", "0.0000"), 15: ("t", "0.00"),
            16: ("cil", "0.0000"), 17: ("cih", "0.0000"), 18: ("zero", "0.0%")}
    for i, (res, c0) in enumerate(placed, start=1):
        r = HR + i
        ws.cell(r, 1, i)
        ws.cell(r, 2, res["company"])
        ws.cell(r, 3, res["ticker"]).font = BOLD
        ws.cell(r, 4, res["bench_name"])
        ws.cell(r, 5, res["bench_ticker"])
        if c0 is None:
            ws.cell(r, 19, res["status"])
            continue
        vcol = get_column_letter(c0 + 1)
        for col, (key, fmt) in link.items():
            ws.cell(r, col, f"=Beta_Calc!{vcol}{ROW[key]}").number_format = fmt
        ws.cell(r, 9).font = BOLD
        ws.cell(r, 9).fill = BETA_FILL
        ws.cell(r, 19, (
            f'=IF(AND(H{r}>={LOW_OBS},R{r}<{STALE_PCT}),"OK",TRIM('
            f'IF(H{r}<{LOW_OBS},"Low observations (<{LOW_OBS}). ","")&'
            f'IF(R{r}>={STALE_PCT},"Illiquid: stale prices, beta may be understated.","")))'))

    widths = [5, 34, 16, 18, 16, 13, 13, 13, 10, 14, 15, 11, 12, 11, 9, 13, 13, 13, 44]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "D5"

    nr = HR + len(placed) + 2
    notes = [
        "Method",
        "Beta = SLOPE(stock returns, benchmark returns) = Cov(Rs, Rm) / Var(Rm); the cross-check formula sits beside it on Beta_Calc.",
        "Returns are simple periodic returns on adjusted close, taken on dates common to the stock and its own benchmark.",
        "The still-forming current day / week / month bar is excluded so a partial period never distorts the last return.",
        "Adjusted Beta (Blume) = 0.67 × raw beta + 0.33.",
        "Std Error = STEYX / SQRT(DEVSQ(x)); 95% CI = Beta ± TINV(0.05, n−2) × Std Error.",
        f"Zero-return days % = share of returns exactly 0 (stale prices). At or above {STALE_PCT:.0%} the stock is thinly traded and beta tends to be understated.",
        "Full calculation for every ticker (prices, returns, all statistics) is on the Beta_Calc sheet.",
    ]
    for i, t in enumerate(notes):
        ws.cell(nr + i, 1, t).font = BOLD if i == 0 else Font()


# ======================================================================================
# UI
# ======================================================================================
def _state_init():
    ss = st.session_state
    ss.setdefault("bm_base", empty_selection())
    ss.setdefault("bm_latest", ss["bm_base"])
    ss.setdefault("bm_ver", 0)        # bumps editor key when the base table is replaced
    ss.setdefault("bm_pick_ver", 0)   # bumps picker key to clear it after "Add"
    ss.setdefault("bm_msg", None)


def _replace_base(df):
    st.session_state["bm_base"] = df.reset_index(drop=True)
    st.session_state["bm_ver"] += 1
    st.rerun()


def render():
    _state_init()
    ss = st.session_state
    uni = load_universe()

    st.title("📈 Multi-Stock Beta")
    st.caption("Beta of many companies at once, each against its own benchmark index. "
               "Data: Yahoo Finance (adjusted close).")

    # ---------------- sidebar settings ----------------
    st.sidebar.markdown("---")
    st.sidebar.header("Beta Settings")
    default_name = st.sidebar.selectbox("Default benchmark", list(BENCHMARKS), index=0, key="bm_default",
                                        help="Applied to every company whose Benchmark is 'Default'.")
    freq_label = st.sidebar.selectbox("Frequency", list(FREQ_MAP), key="bm_freq")
    period = st.sidebar.radio("Period", ["1Y", "2Y", "3Y", "5Y", "Custom"], horizontal=True, key="bm_period")
    if period == "Custom":
        start_d = st.sidebar.date_input("Start", datetime.now() - timedelta(days=1095), key="bm_start")
        end_d = st.sidebar.date_input("End", datetime.now(), key="bm_end")
    else:
        end_d = datetime.now().date()
        start_d = end_d - timedelta(days=365 * int(period[0]))
    period_ok = start_d < end_d
    if not period_ok:
        st.sidebar.error("Start date must be before end date.")
    start_s, end_s = str(start_d), str(end_d + timedelta(days=1))

    if ss["bm_msg"]:
        kind, text = ss["bm_msg"]
        getattr(st, kind)(text)
        ss["bm_msg"] = None

    # ---------------- step 1: choose companies ----------------
    st.subheader("1 · Choose companies")
    if uni.empty:
        st.warning("NSE_Tickers_List.csv / BSE_Codes_List.csv not found next to the app. "
                   "Use 'Add by Yahoo ticker' below.")
    else:
        c1, c2 = st.columns([1, 4])
        exch = c1.radio("Exchange", ["NSE", "BSE"], key="bm_exch")
        sub = uni[uni["Exchange"] == exch]
        picked = c2.multiselect(
            f"Search {exch} companies by name or ticker ({len(sub):,} listed)",
            options=sub["Label"].tolist(), key=f"bm_pick_{ss['bm_pick_ver']}_{exch}",
            placeholder="Start typing a company name or ticker…")
        if st.button("➕ Add selected companies", disabled=not picked):
            rows = sub[sub["Label"].isin(picked)].rename(columns={"Name": "Company"})
            rows = rows[["Company", "Exchange", "Yahoo Ticker"]].to_dict("records")
            new_base, n_add, n_skip = add_rows(ss["bm_latest"], rows)
            msg = f"Added {n_add} company(ies)." + (f" {n_skip} already in the list." if n_skip else "")
            ss["bm_msg"] = ("success" if n_add else "info", msg)
            ss["bm_pick_ver"] += 1
            _replace_base(new_base)

    with st.expander("Company not in the list? Add by Yahoo ticker"):
        m1, m2 = st.columns(2)
        man_t = m1.text_input("Yahoo ticker", key=f"bm_man_t_{ss['bm_pick_ver']}",
                              help="e.g. NEWCO.NS, 543210.BO. A plain symbol is read as NSE, a number as BSE.")
        man_n = m2.text_input("Company name (optional)", key=f"bm_man_n_{ss['bm_pick_ver']}")
        if st.button("Add ticker", disabled=not man_t.strip()):
            sym = normalize_manual_ticker(man_t)
            new_base, n_add, _ = add_rows(ss["bm_latest"], [{
                "Company": man_n.strip() or sym, "Exchange": "Manual", "Yahoo Ticker": sym}])
            ss["bm_msg"] = ("success", f"Added {sym}.") if n_add else ("info", f"{sym} is already in the list.")
            ss["bm_pick_ver"] += 1
            _replace_base(new_base)

    # ---------------- step 2: selection + benchmarks ----------------
    st.subheader("2 · Review selection and set benchmarks")
    if ss["bm_base"].empty:
        st.info("No companies selected yet. Use step 1 to search and add companies.")
        ss["bm_latest"] = ss["bm_base"]
        edited = ss["bm_base"]
    else:
        st.caption(f"'{DEFAULT_LABEL}' uses **{default_name}**. Choose another index per company, or "
                   f"'{CUSTOM_LABEL}' and type any Yahoo index ticker (e.g. ^NSEBANK). "
                   "Tick **Remove** and press the button below to drop rows.")
        edited = st.data_editor(
            ss["bm_base"], key=f"bm_editor_{ss['bm_ver']}", hide_index=True, width="stretch",
            disabled=["Company", "Exchange", "Yahoo Ticker"],
            column_config={
                "Remove": st.column_config.CheckboxColumn("Remove", width="small"),
                "Benchmark": st.column_config.SelectboxColumn(
                    "Benchmark", options=[DEFAULT_LABEL] + list(BENCHMARKS) + [CUSTOM_LABEL], required=True),
                "Custom Benchmark": st.column_config.TextColumn(
                    "Custom Benchmark (Yahoo ticker)", help="Used only when Benchmark = Custom"),
            })
        ss["bm_latest"] = edited

        a1, a2, a3, a4 = st.columns([1.4, 1.6, 1.2, 1])
        if a1.button("🗑 Remove ticked rows", disabled=not bool(edited["Remove"].any())):
            keep = edited[~edited["Remove"].fillna(False)]
            ss["bm_msg"] = ("info", f"Removed {len(edited) - len(keep)} row(s).")
            _replace_base(keep)
        apply_to = a2.selectbox("Set benchmark for ALL rows", [DEFAULT_LABEL] + list(BENCHMARKS),
                                key="bm_apply_to", label_visibility="collapsed")
        if a3.button("Apply to all rows"):
            out = edited.copy()
            out["Benchmark"], out["Custom Benchmark"] = apply_to, ""
            _replace_base(out)
        if a4.button("Clear list"):
            _replace_base(empty_selection())

    # ---------------- step 3: calculate ----------------
    st.subheader("3 · Calculate")
    n_sel = len(edited)
    st.caption(f"{n_sel} compan{'y' if n_sel == 1 else 'ies'} · {freq_label} · {start_d} to {end_d} · "
               f"default benchmark {default_name}")
    if st.button("🚀 Calculate Beta", type="primary", disabled=(n_sel == 0 or not period_ok)):
        with st.status("Calculating beta…", expanded=True) as status:
            st.write("Fetching adjusted-close prices for companies and benchmarks…")
            results = run_analysis(edited, FREQ_MAP[freq_label], start_s, end_s, default_name)
            n_ok = sum(r["prices"] is not None for r in results)
            st.write(f"Aligned dates and computed beta for {n_ok} of {len(results)} rows.")
            xlsx = None
            if n_ok:
                st.write("Building Excel workbook with live formulas…")
                xlsx = build_workbook(results, freq_label, start_d, end_d, default_name)
            status.update(label=f"Done: {n_ok} of {len(results)} calculated", state="complete", expanded=False)
        ss["bm_out"] = {"results": results, "xlsx": xlsx}

    out = ss.get("bm_out")
    if out:
        st.subheader("Beta Summary")
        rows = []
        for r in out["results"]:
            s = r["stats"]
            rows.append({
                "Company": r["company"], "Ticker": r["ticker"], "Benchmark": r["bench_name"],
                "Start": str(s["Start"]) if s else "—", "End": str(s["End"]) if s else "—",
                "Obs": s["Obs"] if s else None, "Beta": s["Beta"] if s else None,
                "Adj. Beta": s["Adj Beta"] if s else None, "R²": s["R2"] if s else None,
                "Std Error": s["SE"] if s else None, "95% CI Low": s["CI Low"] if s else None,
                "95% CI High": s["CI High"] if s else None,
                "Zero-return %": s["Zero %"] * 100 if s else None, "Status": r["status"],
            })
        st.dataframe(
            pd.DataFrame(rows).style.format({
                "Beta": "{:.4f}", "Adj. Beta": "{:.4f}", "R²": "{:.4f}", "Std Error": "{:.4f}",
                "95% CI Low": "{:.4f}", "95% CI High": "{:.4f}", "Zero-return %": "{:.1f}%"}, na_rep="—"),
            width="stretch", hide_index=True)
        if out["xlsx"]:
            st.download_button("📥 Download Excel (all formulas, all tickers)", out["xlsx"],
                               f"Beta_Report_{datetime.now():%Y%m%d_%H%M}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               type="primary")
        else:
            st.error("No row returned usable data, so no workbook was generated.")
    st.caption("⚠️ Educational purposes only. Not financial advice.")
