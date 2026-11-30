"""Beta Calculator: multi-ticker beta, one benchmark index per ticker (default NIFTY 50),
with a fully formula-driven Excel workbook (all tickers on one sheet + a summary sheet)."""
import io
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

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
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
DEFAULT_BENCHMARK = "NIFTY 50"
FREQ_MAP = {"Daily": "1d", "Weekly": "1wk", "Monthly": "1mo"}
MIN_OBS = 12     # below this, beta is not computed
LOW_OBS = 30     # below this, flagged as low-observation


# --------------------------------------------------------------------------------------
# Ticker / benchmark handling
# --------------------------------------------------------------------------------------
def normalize_ticker(raw):
    """RELIANCE -> RELIANCE.NS | 500325 -> 500325.BO | anything with '.', '^' or '=' is kept as typed."""
    t = str(raw).strip().upper()
    if t.startswith("^") or "." in t or "=" in t:
        return t
    if t.isdigit():
        return f"{t}.BO"
    return f"{t}.NS"


def resolve_benchmark(choice, custom, default_name=DEFAULT_BENCHMARK):
    """Returns (display_name, yahoo_ticker) or None when the benchmark cannot be resolved."""
    choice = str(choice).strip() if choice is not None else ""
    if choice in ("", "nan", "None", DEFAULT_LABEL):
        choice = default_name
    if choice == CUSTOM_LABEL:
        c = str(custom).strip().upper() if custom is not None else ""
        return None if c in ("", "NAN", "NONE") else (c, c)
    if choice in BENCHMARKS:
        return choice, BENCHMARKS[choice]
    return None


def parse_tickers(text):
    return [t for t in re.split(r"[,\n;\t ]+", text.upper()) if t.strip()]


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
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
    """Adjusted close series for every symbol; symbols that return nothing are simply absent."""
    out = {}
    symbols = list(symbols)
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


def align_prices(stock, bench):
    df = pd.concat([stock, bench], axis=1, join="inner").dropna()
    df.columns = ["Stock", "Bench"]
    return df


# --------------------------------------------------------------------------------------
# Beta statistics (Python mirror of the Excel formulas, used for the on-screen summary)
# --------------------------------------------------------------------------------------
def compute_beta_stats(prices):
    ret = prices.pct_change().dropna()
    y, x = ret["Stock"].to_numpy(), ret["Bench"].to_numpy()
    n = len(y)
    if n < MIN_OBS:
        return None
    xm, ym = x.mean(), y.mean()
    sxx, syy, sxy = ((x - xm) ** 2).sum(), ((y - ym) ** 2).sum(), ((x - xm) * (y - ym)).sum()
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
    }


def run_analysis(table, interval, start, end, default_name=DEFAULT_BENCHMARK):
    """Returns a list of result dicts, one per (ticker, benchmark) row."""
    jobs, seen = [], set()
    for _, row in table.iterrows():
        raw = row.get("Ticker")
        if raw is None or str(raw).strip() in ("", "nan", "None"):
            continue
        sym = normalize_ticker(raw)
        bench = resolve_benchmark(row.get("Benchmark"), row.get("Custom Benchmark"), default_name)
        if bench is None:
            jobs.append({"ticker": sym, "bench_name": "—", "bench_ticker": "—",
                         "status": "Benchmark not set (Custom selected without a ticker)",
                         "prices": None, "stats": None})
            continue
        key = (sym, bench[1])
        if key in seen:
            continue
        seen.add(key)
        jobs.append({"ticker": sym, "bench_name": bench[0], "bench_ticker": bench[1],
                     "status": "OK", "prices": None, "stats": None})

    wanted = sorted({j["ticker"] for j in jobs if j["status"] == "OK"} |
                    {j["bench_ticker"] for j in jobs if j["status"] == "OK"})
    closes = fetch_closes(tuple(wanted), start, end, interval) if wanted else {}
    missing = [s for s in wanted if s not in closes]
    if missing:  # one retry pass for anything the batch call dropped
        closes.update(fetch_closes(tuple(missing), start, end, interval))

    for j in jobs:
        if j["status"] != "OK":
            continue
        if j["ticker"] not in closes:
            j["status"] = "No price data for ticker"
        elif j["bench_ticker"] not in closes:
            j["status"] = "No price data for benchmark"
        else:
            p = align_prices(closes[j["ticker"]], closes[j["bench_ticker"]])
            stats = compute_beta_stats(p) if len(p) > 1 else None
            if stats is None:
                j["status"] = f"Too few overlapping observations (need at least {MIN_OBS} returns)"
            else:
                j["prices"], j["stats"] = p, stats
    return jobs


# --------------------------------------------------------------------------------------
# Excel workbook: every statistic is a live Excel formula over the price data
# --------------------------------------------------------------------------------------
BLOCK_W = 6          # 5 data columns + 1 spacer
HDR_ROW = 19
FIRST_ROW = 20       # first price row (has no return)
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
LABEL_FILL = PatternFill("solid", fgColor="D9E1F2")
BETA_FILL = PatternFill("solid", fgColor="FFF2CC")
WHITE_BOLD = Font(bold=True, color="FFFFFF")
BLUE = Font(color="0000FF")            # hard-coded inputs
BOLD = Font(bold=True)


def build_workbook(results, freq_label, start, end):
    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws = wb.create_sheet("Beta_Calc")

    ok_idx = 0
    sum_rows = []   # (result, block_col0 or None)
    for res in results:
        if res["status"] != "OK":
            sum_rows.append((res, None))
            continue
        c0 = 1 + ok_idx * BLOCK_W
        ok_idx += 1
        sum_rows.append((res, c0))
        _write_block(ws, c0, res, freq_label)

    _write_summary(ws_sum, sum_rows, freq_label, start, end)
    wb.calculation.fullCalcOnLoad = True
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _write_block(ws, c0, res, freq_label):
    L = lambda off: get_column_letter(c0 + off)
    D, SP, BP, SR, BR = L(0), L(1), L(2), L(3), L(4)
    p = res["prices"]
    n = len(p)
    last = FIRST_ROW + n - 1
    y = f"{SR}{FIRST_ROW + 1}:{SR}{last}"
    x = f"{BR}{FIRST_ROW + 1}:{BR}{last}"

    # header facts (inputs)
    facts = [("Ticker", res["ticker"]), ("Benchmark", res["bench_name"]),
             ("Benchmark Ticker", res["bench_ticker"]), ("Frequency / Prices", f"{freq_label} / Adj. close")]
    for i, (lab, val) in enumerate(facts, start=1):
        ws.cell(i, c0, lab).font = BOLD
        ws.cell(i, c0).fill = LABEL_FILL
        ws.cell(i, c0 + 1, val).font = BLUE

    # formula block
    stat_rows = [
        (5, "Start Date", f"=MIN({D}{FIRST_ROW}:{D}{last})", "dd-mmm-yyyy"),
        (6, "End Date", f"=MAX({D}{FIRST_ROW}:{D}{last})", "dd-mmm-yyyy"),
        (7, "Observations (returns)", f"=COUNT({y})", "0"),
        (8, "BETA  = SLOPE(stock, bench)", f"=SLOPE({y},{x})", "0.0000"),
        (9, "Beta check = Corr × σs / σm", f"=CORREL({y},{x})*STDEV({y})/STDEV({x})", "0.0000"),
        (10, "Adjusted Beta (Blume)", f"=0.67*{SP}8+0.33", "0.0000"),
        (11, "Alpha (per period)", f"=INTERCEPT({y},{x})", "0.0000%"),
        (12, "R-squared", f"=RSQ({y},{x})", "0.0000"),
        (13, "Correlation", f"=CORREL({y},{x})", "0.0000"),
        (14, "Std Error of Beta", f"=STEYX({y},{x})/SQRT(DEVSQ({x}))", "0.0000"),
        (15, "t-stat", f"={SP}8/{SP}14", "0.00"),
        (16, "95% CI Lower", f"={SP}8-TINV(0.05,{SP}7-2)*{SP}14", "0.0000"),
        (17, "95% CI Upper", f"={SP}8+TINV(0.05,{SP}7-2)*{SP}14", "0.0000"),
    ]
    for r, lab, f, fmt in stat_rows:
        a = ws.cell(r, c0, lab)
        a.font, a.fill = BOLD, LABEL_FILL
        b = ws.cell(r, c0 + 1, f)
        b.number_format = fmt
        b.alignment = Alignment(horizontal="right")
        if r == 8:
            a.fill = b.fill = BETA_FILL
            b.font = BOLD

    # column headers
    for off, h in enumerate(["Date", "Stock Price", "Benchmark Price", "Stock Return", "Benchmark Return"]):
        c = ws.cell(HDR_ROW, c0 + off, h)
        c.font, c.fill = WHITE_BOLD, HEAD_FILL
        c.alignment = Alignment(horizontal="center")

    # data
    for k, (dt, row) in enumerate(p.iterrows()):
        r = FIRST_ROW + k
        d = ws.cell(r, c0, dt.to_pydatetime())
        d.number_format = "dd-mmm-yyyy"
        d.font = BLUE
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


def _write_summary(ws, sum_rows, freq_label, start, end):
    ws["A1"] = "Beta Summary"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = (f"Frequency: {freq_label}  |  Window requested: {start} to {end}  |  "
                f"Prices: adjusted close, simple returns  |  Blue = input data, black = formula")
    heads = ["#", "Ticker", "Benchmark", "Benchmark Ticker", "Start Date", "End Date", "Observations",
             "Beta", "Adjusted Beta (Blume)", "Alpha (per period)", "R-squared", "Correlation",
             "Std Error", "t-stat", "95% CI Lower", "95% CI Upper", "Status"]
    HR = 4
    for i, h in enumerate(heads, start=1):
        c = ws.cell(HR, i, h)
        c.font, c.fill = WHITE_BOLD, HEAD_FILL
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[HR].height = 32

    # summary column -> (stat row in block, number format)
    link = {5: (5, "dd-mmm-yyyy"), 6: (6, "dd-mmm-yyyy"), 7: (7, "0"), 8: (8, "0.0000"),
            9: (10, "0.0000"), 10: (11, "0.0000%"), 11: (12, "0.0000"), 12: (13, "0.0000"),
            13: (14, "0.0000"), 14: (15, "0.00"), 15: (16, "0.0000"), 16: (17, "0.0000")}
    for i, (res, c0) in enumerate(sum_rows, start=1):
        r = HR + i
        ws.cell(r, 1, i)
        ws.cell(r, 2, res["ticker"]).font = BOLD
        ws.cell(r, 3, res["bench_name"])
        ws.cell(r, 4, res["bench_ticker"])
        if c0 is None:
            ws.cell(r, 17, res["status"])
            continue
        vcol = get_column_letter(c0 + 1)
        for col, (srow, fmt) in link.items():
            cell = ws.cell(r, col, f"=Beta_Calc!{vcol}{srow}")
            cell.number_format = fmt
        ws.cell(r, 8).font = BOLD
        ws.cell(r, 8).fill = BETA_FILL
        ws.cell(r, 17, f'=IF(G{r}<{LOW_OBS},"Low observations (<{LOW_OBS})","OK")')

    widths = [5, 18, 18, 17, 13, 13, 13, 10, 14, 15, 11, 12, 11, 9, 13, 13, 34]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "C5"

    nr = HR + len(sum_rows) + 2
    notes = [
        "Method",
        "Beta = SLOPE(stock returns, benchmark returns) = Cov(Rs, Rm) / Var(Rm). Cross-check formula sits next to it on Beta_Calc.",
        "Returns are simple periodic returns computed from adjusted close prices, on dates common to the stock and its benchmark.",
        "Adjusted Beta (Blume) = 0.67 × raw beta + 0.33.",
        "Std Error = STEYX / SQRT(DEVSQ(x)); 95% CI = Beta ± TINV(0.05, n−2) × Std Error.",
        "Each ticker's full calculation (prices, returns and all statistics above) is on the Beta_Calc sheet.",
    ]
    for i, t in enumerate(notes):
        ws.cell(nr + i, 1, t).font = BOLD if i == 0 else Font()


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Beta Calculator", page_icon="📈", layout="wide")
    st.title("📈 Beta Calculator")
    st.caption("Beta of many stocks, each against its own benchmark index. Data: Yahoo Finance (adjusted close).")

    # sidebar
    st.sidebar.header("Settings")
    default_bench = st.sidebar.selectbox("Default benchmark", list(BENCHMARKS), index=0,
                                             help="Used for every row whose Benchmark is 'Default'.")
    freq_label = st.sidebar.selectbox("Frequency", list(FREQ_MAP))
    period = st.sidebar.radio("Period", ["1Y", "2Y", "3Y", "5Y", "Custom"], horizontal=True)
    if period == "Custom":
        start_d = st.sidebar.date_input("Start", datetime.now() - timedelta(days=1095))
        end_d = st.sidebar.date_input("End", datetime.now())
    else:
        end_d = datetime.now().date()
        start_d = end_d - timedelta(days=365 * int(period[0]))
    start_s, end_s = str(start_d), str(end_d + timedelta(days=1))

    # ticker table
    st.session_state.setdefault("table", pd.DataFrame({
        "Ticker": ["RELIANCE", "TCS", "HDFCBANK"], "Benchmark": [DEFAULT_LABEL] * 3,
        "Custom Benchmark": [""] * 3}))
    st.session_state.setdefault("editor_ver", 0)
    st.session_state.setdefault("latest", st.session_state["table"])

    with st.expander("Paste many tickers at once", expanded=False):
        bulk = st.text_area("Tickers (comma, space or line separated)", height=100,
                            help="NSE symbol (RELIANCE), BSE code (500325) or full Yahoo ticker (INFY.NS).")
        if st.button("Add to table"):
            cur = st.session_state["latest"]
            have = set(cur["Ticker"].astype(str).str.upper())
            new = [t for t in parse_tickers(bulk) if t not in have]
            if new:
                add = pd.DataFrame({"Ticker": new, "Benchmark": [DEFAULT_LABEL] * len(new),
                                    "Custom Benchmark": [""] * len(new)})
                st.session_state["table"] = pd.concat([cur, add], ignore_index=True)
                st.session_state["editor_ver"] += 1
                st.rerun()

    st.markdown("**Tickers and benchmarks** — NSE symbol, BSE code or Yahoo ticker. "
                f"'{DEFAULT_LABEL}' = {default_bench}. Pick '{CUSTOM_LABEL}' to type any Yahoo index ticker.")
    edited = st.data_editor(
        st.session_state["table"], key=f"editor_{st.session_state['editor_ver']}",
        num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", required=True),
            "Benchmark": st.column_config.SelectboxColumn(
                "Benchmark", options=[DEFAULT_LABEL] + list(BENCHMARKS) + [CUSTOM_LABEL],
                default=DEFAULT_LABEL, required=True),
            "Custom Benchmark": st.column_config.TextColumn(
                "Custom Benchmark (Yahoo ticker)", help="Only used when Benchmark = Custom, e.g. ^NSEI"),
        })
    st.session_state["latest"] = edited

    if st.button("🚀 Calculate Beta", type="primary"):
        with st.spinner("Fetching prices and calculating..."):
            results = run_analysis(edited, FREQ_MAP[freq_label], start_s, end_s, default_bench)
            if not results:
                st.warning("Add at least one ticker.")
            else:
                st.session_state["out"] = {
                    "results": results,
                    "xlsx": build_workbook(results, freq_label, start_d, end_d)
                    if any(r["status"] == "OK" for r in results) else None,
                }

    out = st.session_state.get("out")
    if out:
        rows = []
        for r in out["results"]:
            s = r["stats"]
            rows.append({
                "Ticker": r["ticker"], "Benchmark": r["bench_name"],
                "Obs": s["Obs"] if s else None, "Beta": s["Beta"] if s else None,
                "Adj. Beta": s["Adj Beta"] if s else None, "R²": s["R2"] if s else None,
                "Std Error": s["SE"] if s else None, "95% CI Low": s["CI Low"] if s else None,
                "95% CI High": s["CI High"] if s else None,
                "Status": ("Low observations" if s and s["Obs"] < LOW_OBS else "OK") if s else r["status"],
            })
        st.subheader("Beta Summary")
        st.dataframe(pd.DataFrame(rows).style.format(
            {"Beta": "{:.4f}", "Adj. Beta": "{:.4f}", "R²": "{:.4f}", "Std Error": "{:.4f}",
             "95% CI Low": "{:.4f}", "95% CI High": "{:.4f}"}, na_rep="—"),
            width="stretch", hide_index=True)
        if out["xlsx"]:
            st.download_button("📥 Download Excel (all formulas)", out["xlsx"],
                               f"Beta_Report_{datetime.now():%Y%m%d}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               type="primary")
        else:
            st.error("No ticker returned usable data, so no workbook was generated.")


if __name__ == "__main__":
    main()
