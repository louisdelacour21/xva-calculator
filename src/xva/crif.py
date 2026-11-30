"""CRIF-style file of the margin sensitivities: one row per trade, sub-curve and vertex, what a SIMM calculator reads.

Column names follow the industry Common Risk Interchange Format; no ISDA parameter is used or shipped, so the file can
go to a licensed calculator while our own engine reads it back. Trades in full terms are revalued vertex by vertex;
positions known in part come as the par swap that initial_margin prices them as; notional-only positions as Schedule
rows. A position of unknown direction has no signed sensitivity, so it is left out and named.
shortcut: EUR only, no AmountUSD column (the engine has no FX rate), upgrade when a second currency comes in.
"""
import numpy as np
import pandas as pd

from .initial_margin import CURVES, LABELS, LEVELS, SCHEDULE_WORST, VERTICES, _known_coupons, _position, _pv, margin, trade_ladders
from .market import Market
from .risk import rate_shock

SUBCURVE = {"estr": "OIS", "euribor6m": "Libor6m"}
COLUMNS = ["TradeID", "IMModel", "ProductClass", "RiskType", "Qualifier", "Bucket", "Label1", "Label2", "Amount",
           "AmountCurrency", "Basis"]


def _rows(trade_id: str, s: np.ndarray, basis: str) -> list:
    return [{"TradeID": trade_id, "IMModel": "SIMM", "ProductClass": "RatesFX", "RiskType": "Risk_IRCurve", "Qualifier": "EUR",
             "Bucket": "", "Label1": LABELS[k], "Label2": SUBCURVE[c], "Amount": float(s[i, k]), "AmountCurrency": "EUR", "Basis": basis}
            for i, c in enumerate(CURVES) for k in range(len(LABELS)) if s[i, k] != 0]


def crif(trades, positions, market: Market, p: dict) -> tuple[pd.DataFrame, list]:
    """(CRIF table, names of the positions left out because their direction is unknown)."""
    rows, left_out = [], []
    for tr, s in zip(trades, trade_ladders(trades, market)):
        rows += _rows(tr.name, s, "Trade revalued")
    for q in positions:
        level, _, s = _position(q, market, p)
        if level == 4:
            rows.append({"TradeID": q["name"], "IMModel": "Schedule", "ProductClass": "Rates", "RiskType": "Notional", "Qualifier": "",
                         "Bucket": "", "Label1": "", "Label2": "", "Amount": float(q["notional"]), "AmountCurrency": "EUR",
                         "Basis": LEVELS[4]})
        elif q["side"] is None:
            left_out.append(q["name"])
        else:
            basis = "Par swap equivalent, " + LEVELS[level] if q["maturity"] is not None else "DV01 on the riskiest vertex"
            rows += _rows(q["name"], q["side"] * s, basis)
    return pd.DataFrame(rows, columns=COLUMNS), left_out


def ladder_of(df: pd.DataFrame) -> np.ndarray:
    """2 × 12 ladder rebuilt from the EUR interest-rate delta rows of a CRIF."""
    s = np.zeros((len(CURVES), len(VERTICES)))
    d = df[(df["IMModel"] == "SIMM") & (df["RiskType"] == "Risk_IRCurve") & (df["Qualifier"] == "EUR")]
    curve = {v: i for i, v in enumerate(SUBCURVE.values())}
    for c, label, amount in zip(d["Label2"], d["Label1"], d["Amount"]):
        s[curve[c], LABELS.index(label)] += amount
    return s


def crif_margin(df: pd.DataFrame, p: dict) -> float:
    """Margin computed from the file alone: our SIMM-style formula on the deltas plus the worst schedule rate on notionals."""
    notional = df.loc[(df["IMModel"] == "Schedule") & (df["RiskType"] == "Notional"), "Amount"].sum()
    return margin(ladder_of(df), p) + SCHEDULE_WORST * float(notional)


def explain(trades, market: Market, move_bp: np.ndarray) -> dict:
    """P&L of the trades under a move of the zero curves (bp at the 12 vertices, both curves): CRIF deltas against full
    revaluation; the gap is the convexity the margin ignores."""
    if not trades:
        return {"predicted": 0.0, "revalued": 0.0, "unexplained": 0.0}
    predicted = float(trade_ladders(trades, market).sum((0, 1)) @ move_bp)
    frozen = _known_coupons(trades, market)
    shape = lambda t: np.interp(t, VERTICES, move_bp)
    revalued = float((_pv(frozen, rate_shock(market, shape, 1e-4)) - _pv(frozen, market)).sum())
    return {"predicted": predicted, "revalued": revalued, "unexplained": revalued - predicted}
