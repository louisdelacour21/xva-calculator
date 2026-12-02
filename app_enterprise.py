"""XVA desk: the same engine as app_workstation.py in five guided steps, Excel in, results and the Python behind each one out.

  launch.bat          (or: streamlit run app_enterprise.py)
Started this way, everything runs on this computer: no data leaves it."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC = str(Path(__file__).parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
stamp = max(f.stat().st_mtime_ns for f in Path(SRC, "xva").glob("*.py"))
if getattr(sys.modules.get("xva"), "stamp", None) != stamp:  # same purge as app_workstation.py: new engine files, fresh modules
    for name in [m for m in sys.modules if m.split(".")[0] == "xva"]:
        del sys.modules[name]
    import xva
    xva.stamp = stamp
from xva.bundle import bundle  # noqa: E402
from xva.inputs import SETTINGS, InputError, build_config, default_settings, default_tables, demo_book, load_files, parse_stress, workbook  # noqa: E402
from xva.onepager import one_pager  # noqa: E402
from xva.pipeline import IM_LABEL, counterparty_book, full_stack, pnl_explain, results_workbook, run, sample_next_day, sensitivity_table, stress_table  # noqa: E402

NAVY, BLUE, PALE = "#002A68", "#0046AD", "#ABC6EF"
STEPS = ["Data", "Check", "Run", "Results", "Exports"]
PRECISION = {"Quick": 2_000, "Standard": 10_000, "High": 50_000}
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
col = st.column_config
ss = st.session_state
ONLINE = "streamlit.app" in (st.context.url or "")  # the public demo: visitors start from the demo data

st.set_page_config(page_title="XVA desk", page_icon=":material/account_balance:", layout="wide")
st.html(f"""<style>
.st-key-masthead{{background:{NAVY};color:#fff;padding:14px 22px;border-radius:4px;border-bottom:4px solid {BLUE}}}
.st-key-masthead p{{color:#fff;margin:0}}
.st-key-masthead .title{{font-size:1.35rem;font-weight:700;letter-spacing:.02em}}
.st-key-masthead .sub{{color:{PALE};font-size:.9rem}}
.st-key-stepper button{{border-radius:2px}}
.st-key-stepper button:disabled{{opacity:.45}}
[data-testid=stMetricValue]{{font-size:1.4rem;color:{NAVY}}}
@media (prefers-color-scheme: dark){{[data-testid=stMetricValue]{{color:{PALE}}}}}
</style>""")


@st.cache_data(max_entries=8, show_spinner=False)
def run_cached(config: str, stamp: int) -> dict:
    return run(json.loads(config))


@st.cache_data(max_entries=8, show_spinner=False)
def stress_cached(config: str, scenarios: str, stamp: int) -> pd.DataFrame:
    return stress_table(json.loads(config), json.loads(scenarios))


@st.cache_data(max_entries=8, show_spinner=False)
def pnl_cached(ref: str, cur: str, stamp: int) -> pd.DataFrame:
    return pnl_explain(json.loads(ref), json.loads(cur))


@st.cache_data(max_entries=8, show_spinner=False)
def sens_cached(config: str, n: int, stamp: int) -> pd.DataFrame:
    return sensitivity_table(json.loads(config), n)


@st.cache_data(max_entries=4, show_spinner=False)
def book_cached(tables: dict, settings: dict, stamp: int) -> pd.DataFrame:
    return counterparty_book(tables, settings)


def money(v: float) -> str:
    if abs(v) < 1e3:
        return f"{v:,.0f} €"
    return f"{v / 1e6:,.2f} M€" if abs(v) >= 1e6 else f"{v / 1e3:,.1f} k€"


def show(df: pd.DataFrame, decimals: int = 0):
    df = df.copy()
    for c in df.select_dtypes("number"):
        df[c] = df[c].round(4 if c.lower().endswith(("%", "bp")) else decimals)
    st.dataframe(df, hide_index=True, height="content" if len(df) <= 20 else "auto",
                 column_config={c: col.NumberColumn(format="localized") for c in df.select_dtypes("number")})


def code_button(analysis: str, cfg: dict, result, extra: dict | None = None, label="Download the Python code"):
    """The zip that recomputes this result outside the app and checks it finds the same figures."""
    st.download_button(label, lambda: bundle(analysis, cfg, result, extra), f"xva_{analysis}_{ss.run_id}.zip", "application/zip",
                       on_click="ignore", icon=":material/code:", type="secondary",
                       help="run.py, your inputs and the engine exactly as it ran. Unzip, then: pip install -r requirements.txt, "
                            "python run.py. It recomputes these figures and says whether they match.")


def go(step: int):
    ss.step = step


def errors_box(errors: list, title: str):
    st.error(title + "\n\n" + "\n".join(f"- {e}" for e in errors[:30]) + (f"\n- and {len(errors) - 30} more" if len(errors) > 30 else ""))


if "step" not in ss:
    ss.step, ss.desk_tables, ss.desk_settings, ss.source, ss.done, ss.uploads = 0, None, default_settings(), None, None, 0

# Inputs as they stand, checked on every rerun: each step sees the same verdict
books = sorted({str(v) for v in ss.desk_tables["trades"]["netting_set"].dropna() if str(v).strip()}) if ss.desk_tables else []
cfg, errors = None, []
if ss.desk_tables:
    try:
        cfg = build_config(ss.desk_tables, ss.desk_settings, ss.get("book") if ss.get("book") in books else (books[0] if books else None))
    except InputError as e:
        errors = e.errors
open_upto = 0 if not ss.desk_tables else 1 if cfg is None else 4 if ss.done else 2

with st.container(key="masthead"):
    st.html('<p class="title">XVA desk</p><p class="sub">CVA, DVA, FVA, MVA and KVA of a netting set of EUR swaps. '
            'Fill the Excel template, check, run, read, export. Every result comes with the Python code that produced it.</p>')
ss.step = min(ss.step, open_upto)
with st.container(key="stepper"):
    for i, (c, name) in enumerate(zip(st.columns(5), STEPS)):
        mark = "check_circle" if i < ss.step else "arrow_circle_right" if i == ss.step else "radio_button_unchecked"
        c.button(f"{i + 1}. {name}", key=f"step_{i}", icon=f":material/{mark}:", width="stretch", on_click=go, args=(i,),
                 type="primary" if i == ss.step else "secondary", disabled=i > open_upto)
st.write("")

# 1. Data
if ss.step == 0:
    st.subheader("Your data")
    st.write("Fill the template in Excel: one sheet per table (trades, curves, credit, vols, CSA and settings), a README sheet explains each "
             "column. Then upload it here. Only the sheets you fill are replaced, the others keep the template's values.")
    a, b = st.columns(2, gap="large")
    with a:
        st.download_button("Download the Excel template", lambda: workbook(default_tables(), default_settings(), readme=True),
                           "xva_input_template.xlsx", XLSX, on_click="ignore", icon=":material/download:", type="secondary" if ONLINE else "primary", width="stretch")
        if st.button("Use the demo data instead", icon=":material/science:", type="primary" if ONLINE else "secondary", width="stretch"):
            ss.desk_tables, ss.desk_settings, ss.source, ss.done, ss.desk_notes, ss.desk_upload_errors = default_tables(), default_settings(), "demo data (synthetic)", None, [], []
            st.rerun()
    with b:
        uploads = st.file_uploader("Upload your workbook or CSV files", type=["xlsx", "xlsm", "csv", "txt"], accept_multiple_files=True,
                                   key=f"files_{ss.uploads}")
        if ONLINE:
            st.caption("Public demo on a shared free server: files are read in memory and never stored. "
                       "For a confidential book, run launch.bat on your own computer.")
    if uploads:
        try:
            tables, settings, notes = load_files([(f.name, f.getvalue()) for f in uploads])
        except InputError as e:
            ss.desk_upload_errors = e.errors  # a refused file changes nothing
        else:
            base = default_tables()
            if "trades" in tables and "positions" not in tables:  # the demo positions would inflate the margin of the uploaded book
                base["positions"] = base["positions"].iloc[0:0]
            ss.desk_tables, ss.desk_settings, ss.done, ss.desk_upload_errors = base | tables, default_settings() | settings, None, []
            ss.source, ss.desk_notes = ", ".join(f.name for f in uploads), notes
        ss.uploads += 1
        st.rerun()
    if ss.get("desk_upload_errors"):
        errors_box(ss.desk_upload_errors, "This file was not loaded. Fix these lines and upload it again:")
    if ss.desk_tables:
        st.success(f"Loaded: {ss.source}.")
        for note in ss.get("desk_notes", []):
            st.caption(note)
        st.dataframe(pd.DataFrame([{"table": k, "rows": len(v)} for k, v in ss.desk_tables.items()]), hide_index=True, width=320)
        with st.expander(f"Trades ({len(ss.desk_tables['trades'])})", expanded=True):
            show(ss.desk_tables["trades"], 2)
        a, b, _ = st.columns([1, 1, 2])
        a.download_button("Download these inputs (Excel)", lambda: workbook(ss.desk_tables, ss.desk_settings), "xva_inputs.xlsx", XLSX,
                          on_click="ignore", icon=":material/download:", width="stretch")
        b.button("Next: check", type="primary", icon=":material/arrow_forward:", on_click=go, args=(1,), width="stretch")

# 2. Check
elif ss.step == 1:
    st.subheader("Check")
    if len(books) > 1:
        st.selectbox("Netting set to price", books, key="book", help="The file holds several: one is priced at a time.")
    if errors:
        errors_box(errors, f"{len(errors)} problem(s) to fix in the file before running:")
        st.button("Back to the data", icon=":material/arrow_back:", on_click=go, args=(0,))
    else:
        st.success(f"All {len(cfg['trades'])} trade(s) read correctly" + (f", {len(cfg['candidates'])} candidate(s) to price." if cfg["candidates"] else "."))
        for w in cfg["warnings"]:
            st.warning(w)
        s = ss.desk_settings
        csa = (f"yes: thresholds {money(s['threshold_counterparty'])} / {money(s['threshold_bank'])}, MTA {money(s['mta'])}, "
               f"margin period {s['mpor_days']} business days") if s["csa_enabled"] else "no: uncollateralised"
        show(pd.DataFrame({"input": ["Valuation date", "Netting set", "Collateral (CSA)", "Counterparty", "Curves", "Stress scenarios",
                                     "Positions outside the trade list"],
                           "as read": [cfg["valuation_date"], ss.get("book") or "all trades", csa,
                                       f"{s['sector']}, {s['quality']}, recovery {s['counterparty_recovery_pct']:g}%",
                                       f"{len(ss.desk_tables['curves'])} pillars (€STR and EURIBOR 6M)", str(len(ss.desk_tables["stress"])),
                                       str(len(cfg["positions"]))]}))
        st.button("Next: run", type="primary", icon=":material/arrow_forward:", on_click=go, args=(2,))

# 3. Run
elif ss.step == 2:
    st.subheader("Run")
    precision = st.segmented_control("Precision", list(PRECISION), default="Standard", key="precision",
                                     help="Number of simulated paths. More paths, smaller Monte Carlo error, longer run.")
    st.caption(f"{PRECISION[precision or 'Standard']:,} simulated paths. The standard error of each figure is shown with the results.")
    with_stress = st.checkbox(f"Stress test ({len(ss.desk_tables['stress'])} scenario(s) from your file)", value=len(ss.desk_tables["stress"]) > 0 and not ONLINE,
                              disabled=not len(ss.desk_tables["stress"]), help="Full revaluation per scenario: about one run each.")
    with_sens = st.checkbox("Sensitivities per curve pillar", help="About 14 extra runs: bump each pillar by 1 bp, then the vols by 1%.")
    with st.expander("Advanced settings"):
        a, b, c = st.columns(3)
        seed = a.number_input("Random seed", *map(int, SETTINGS["seed"]), int(ss.desk_settings["seed"]), help="Same seed, same figures.")
        step_m = b.number_input("Time step (months)", *map(int, SETTINGS["grid_step_months"]), int(ss.desk_settings["grid_step_months"]))
        pfe = c.number_input("PFE level (%)", *map(float, SETTINGS["pfe_level_pct"]), float(ss.desk_settings["pfe_level_pct"]), 0.5)
    if st.button("Run", type="primary", icon=":material/play_arrow:"):
        ss.desk_settings |= {"paths": PRECISION[precision or "Standard"], "seed": int(seed), "grid_step_months": int(step_m), "pfe_level_pct": pfe}
        try:
            config = build_config(ss.desk_tables, ss.desk_settings, ss.get("book") if ss.get("book") in books else (books[0] if books else None))
            scenarios = parse_stress(ss.desk_tables["stress"]) if with_stress else None
        except InputError as e:
            errors_box(e.errors, "These inputs cannot run:")
            st.stop()
        key = json.dumps(config, sort_keys=True)
        try:
            with st.spinner(f"Simulating {config['paths']:,} paths..."):
                r = run_cached(key, stamp)
            if scenarios:
                with st.spinner("Revaluing each stress scenario..."):
                    stress_cached(key, json.dumps(scenarios), stamp)
            if with_sens:
                with st.spinner("Bumping and revaluing..."):
                    sens_cached(key, min(config["paths"], 4_000), stamp)  # ~14 revaluations: same cap as the workstation default
        except Exception as e:  # numbers only the engine can reject: say which, keep the inputs
            st.error(f"The calculation failed: {e}")
            st.stop()
        if ss.get("done") and ss.done["config"] != key:
            ss.desk_previous = ss.done["config"]  # the reference of the P&L explain
        ss.done = {"config": key, "scenarios": json.dumps(scenarios) if scenarios else None,
                   "sens": min(config["paths"], 4_000) if with_sens else None}
        ss.step = 3
        st.rerun()

# 4 and 5 read the last run
else:
    key, done = ss.done["config"], ss.done
    config, r = json.loads(key), run_cached(key, stamp)
    ss.run_id = r["audit"]["run ID"]
    stress_df = stress_cached(key, done["scenarios"], stamp) if done["scenarios"] else None
    sens_df = sens_cached(key, done["sens"], stamp) if done["sens"] else None
    failed = r["validation"].query("status == 'FAIL'")
    st.caption(f"Run {ss.run_id}, engine {r['audit']['engine']}, {config['paths']:,} paths, valuation date {config['valuation_date']}. "
               f"Controls: {(r['validation']['status'] == 'pass').sum()} passed, {len(failed)} failed.")
    if len(failed):
        st.warning("Controls failed on this run: " + "; ".join(failed["check"]) + ".")

    if ss.step == 3:
        x = r["xva"]
        tab = st.tabs(["XVA", "P&L explain", "Counterparties", "Initial margin", "Capital", "Stress", "Sensitivities", "Controls"])
        with tab[0]:
            c = st.columns(3)
            c[0].metric("Mark-to-market", money(r["V0"]))
            c[1].metric("Total XVA", money(x["Total XVA"][0]), help="CVA − DVA + FCA − FBA: the cost to the bank.")
            c[2].metric("Adjusted value", money(x["Adjusted value"][0]))
            for c, k in zip(st.columns(4), ["CVA", "DVA", "FCA", "FBA"]):
                c.metric(k, money(x[k][0]))
                c.caption(f"± {money(1.96 * x[k][1])} at 95%")
            c = st.columns(3)
            c[0].metric("MVA (central)", money(r["im"]["mva"]["central"]))
            c[1].metric("KVA", money(r["kva"]["value"]))
            c[2].metric("XVA including MVA and KVA", money(full_stack(r)))
            st.info(f"**In plain words.** The risk-free value of these trades is {money(r['V0'])}. "
                    f"The bank expects to lose {money(x['CVA'][0])} if the counterparty defaults (CVA), "
                    f"and its own default risk is worth {money(x['DVA'][0])} to it (DVA). "
                    f"Funding the uncollateralised part costs {money(x['FCA'][0] - x['FBA'][0])} net (FCA − FBA). "
                    f"All in, the trades are worth {money(x['Adjusted value'][0])} to the bank: that is what a trader "
                    "charges for or reserves.", icon=":material/lightbulb:")
            st.markdown("**Exposure profiles (EUR)**")
            st.line_chart(r["profiles"], color=[BLUE, "#BA0C2F", NAVY, PALE][:len(r["profiles"].columns)])
            st.markdown("**Per trade**")
            show(r["trades"])
            code_button("xva", config, r)
        with tab[1]:
            st.caption("Why the XVA moved since a reference run: one input is swapped at a time (time, rates, vols, credit, "
                       "trades) on the same random paths, so the steps add up exactly to the total change.")
            prev = ss.get("desk_previous")
            choices = (["Previous run"] if prev and prev != key else []) + ["Sample next day"]
            against = st.segmented_control("Explain against", choices, default=choices[0], key="desk_pnl_against",
                                           help="Previous run: change the inputs (tomorrow's curves, spreads...) and run again. "
                                                "Sample next day: one day later, curves +3 bp, counterparty spreads +5%, vols +2%.")
            if against == "Sample next day":
                ref, cur = key, json.dumps(sample_next_day(config), sort_keys=True)
            else:
                ref, cur = prev, key
            if st.button("Explain", type="primary", icon=":material/waterfall_chart:", key="desk_pnl_go",
                         help="About seven XVA revaluations: under a minute at the standard precision."):
                with st.spinner("Revaluing one input at a time..."):
                    ss.desk_pnl = (ref, cur, pnl_cached(ref, cur, stamp))
            if ss.get("desk_pnl") and ss.desk_pnl[:2] == (ref, cur):
                pnl = ss.desk_pnl[2]
                steps = pnl.iloc[1:-2]
                c = st.columns(3)
                c[0].metric("CVA, reference", money(pnl["CVA"].iloc[0]))
                c[1].metric("CVA, current", money(pnl["CVA"].iloc[-1]), money(pnl["CVA"].iloc[-2]), delta_color="inverse")
                main = steps.loc[steps["CVA"].abs().idxmax()]
                c[2].metric("Main driver", main["step"], money(main["CVA"]), delta_color="inverse")
                st.markdown("**CVA change by step (EUR)**")
                st.bar_chart(steps.set_index("step")["CVA"], color=BLUE, horizontal=True, sort=False)
                show(pnl)
                if abs(steps["CVA"].iloc[-1]) > 0:
                    st.warning("The two runs differ in paths, seed or grid step: part of the change is Monte Carlo noise.")
        with tab[2]:
            own = len(ss.desk_tables["counterparties"]) > 0
            book = ss.desk_tables if own else demo_book()
            st.caption("XVA per counterparty, each netting set on its own credit curve: its quoted 5Y CDS when it has one, "
                       "else a proxy spread by rating × sector × region (the intersection method of CRR art. 383). "
                       "Same market, vols and CSA for all. The other tabs use the credit table of your inputs.")
            if not own:
                st.info("Your inputs have no counterparties sheet: this is a SYNTHETIC demo book of four counterparties. "
                        "Add the sheet (netting_set, rating, sector, region, cds_5y_bp, recovery_pct) to price your own.",
                        icon=":material/info:")
            if st.button("Price the book", type="primary", icon=":material/groups:", key="desk_book_go",
                         help="One XVA run per counterparty at the precision of the last run."):
                try:
                    with st.spinner("Pricing each counterparty..."):
                        ss.desk_book = (ss.run_id, own, book_cached(book, ss.desk_settings, stamp))
                except InputError as e:
                    errors_box(e.errors, "The counterparties cannot be priced:")
            if ss.get("desk_book") and ss.desk_book[:2] == (ss.run_id, own):
                df = ss.desk_book[2]
                each, total = df.iloc[:-1], df.iloc[-1]
                c = st.columns(3)
                c[0].metric("CVA, whole book", money(total["CVA"]))
                c[1].metric("Total XVA, whole book", money(total["Total XVA"]))
                c[2].metric("Largest CVA", each["Counterparty"].iloc[0], f"{each['Share of CVA (%)'].iloc[0]:.0f}% of the book",
                            delta_color="off")
                st.markdown("**CVA by counterparty (EUR)**")
                st.bar_chart(each.set_index("Counterparty")["CVA"], color=BLUE, horizontal=True, sort=False)
                show(df)
                st.caption("Proxy grid SYNTHETIC (market/cds_proxy.yaml): a desk calibrates it on its own CDS universe. "
                           "No netting across counterparties: the book CVA is the sum.")
        with tab[3]:
            im = r["im"]
            st.caption(IM_LABEL + ". From the trades and the positions outside the trade list, with how far the estimate can go.")
            c = st.columns(4)
            c[0].metric("Initial margin, central", money(im["central"]))
            c[1].metric("Low", money(im["low"]))
            c[2].metric("High", money(im["high"]))
            c[3].metric("MVA, central", money(im["mva"]["central"]))
            st.markdown(f"**CRIF-style sensitivities** ({len(im['crif'])} lines). Margin rebuilt from them: {money(im['crif margin'])}.")
            show(im["crif"], 2)
            code_button("margin", config, r)
        with tab[4]:
            k = r["capital"]
            for c, name in zip(st.columns(4), ["EAD", "BA-CVA capital (reduced)", "Total capital", "Accounting CVA"]):
                c.metric(name, money(k[name]))
            show(pd.DataFrame({"measure": list(k), "value": [float(v) for v in k.values()]}))
            st.caption("SA-CCR for a single EUR hedging set (CRE52) and reduced BA-CVA with one counterparty (MAR50): a regulatory charge, not a price.")
            code_button("capital", config, r)
        with tab[5]:
            if stress_df is None:
                st.info("Not run. Tick the stress test in step 3 to add it.")
            else:
                show(stress_df)
                code_button("stress", config, stress_df, {"scenarios": json.loads(done["scenarios"])})
        with tab[6]:
            if sens_df is None:
                st.info("Not run. Tick the sensitivities in step 3 to add them.")
            else:
                st.caption("Change in each adjustment for +1 bp on each pillar and on all, then +1% of the vols, in EUR.")
                show(sens_df, 1)
                code_button("sensitivities", config, sens_df, {"paths": done["sens"]})
        with tab[7]:
            show(r["validation"])
            for check in r["checks"]:
                st.warning(check)
        st.button("Next: exports", type="primary", icon=":material/arrow_forward:", on_click=go, args=(4,))

    else:
        st.subheader("Exports")
        st.write("Everything from this run, to file or send. The Python code rebuilds the figures on any computer with Python.")
        a, b = st.columns(2, gap="large")
        with a:
            st.download_button("Results workbook (Excel)", lambda: results_workbook(r, stress_df, sens_df, [r["audit"]]),
                               f"xva_results_{ss.run_id}.xlsx", XLSX, on_click="ignore", icon=":material/table_view:", width="stretch")
            st.download_button("One-page report (HTML, print to PDF)", lambda: one_pager(r, config), f"xva_report_{ss.run_id}.html",
                               "text/html", on_click="ignore", icon=":material/description:", width="stretch")
            st.download_button("CRIF-style file (CSV)", lambda: r["im"]["crif"].to_csv(index=False), f"xva_crif_{ss.run_id}.csv",
                               "text/csv", on_click="ignore", icon=":material/list_alt:", width="stretch",
                               help=IM_LABEL + ".")
        with b:
            st.download_button("Inputs of this run (Excel)", lambda: workbook(ss.desk_tables, ss.desk_settings), f"xva_inputs_{ss.run_id}.xlsx", XLSX,
                               on_click="ignore", icon=":material/upload_file:", width="stretch", help="Upload it in step 1 to rerun the same inputs.")
            code_button("xva", config, r, label="Python code of the whole run")
        st.caption(f"Computed {r['audit']['computed (UTC)']} UTC in {r['seconds']:.1f} s.")
