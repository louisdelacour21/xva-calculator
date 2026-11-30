import numpy as np
import pytest

from xva.crif import COLUMNS, crif, crif_margin, explain, ladder_of
from xva.initial_margin import LABELS, ladder, load_params, synthetic_im, trade_ladders
from xva.market import sample_market
from xva.products import swap

MKT = sample_market()
TABLE = load_params()
OWN = {"rw": TABLE["risk_weight_bp"].to_numpy(), "rho": TABLE[[f"rho_{v}" for v in LABELS]].to_numpy(), "phi": 0.98, "threshold": 1e12}
TRADES = [swap("A", "irs", 1, 10e6, 0.025, 0.0, 10), swap("B", "ois", -1, 20e6, 0.02, -1.0, 4)]


def position(**kw):
    return {"name": "x", "side": 1, "notional": None, "dv01": None, "maturity": None} | kw


def test_trade_ladders_add_up_to_the_netting_set():
    assert trade_ladders(TRADES, MKT).sum(0) == pytest.approx(ladder(TRADES, MKT))


def test_read_back_gives_the_engine_margin():
    positions = [position(name="P1", dv01=1000.0, maturity=7.0), position(name="P2", notional=3e7, maturity=4.0, side=-1),
                 position(name="P3", dv01=500.0), position(name="P4", notional=1e7, side=None)]
    df, left_out = crif(TRADES, positions, MKT, OWN)
    assert list(df.columns) == COLUMNS and left_out == []
    assert set(df["TradeID"]) == {"A", "B", "P1", "P2", "P3", "P4"}
    assert set(df.loc[df["IMModel"] == "SIMM", "Label2"]) == {"OIS", "Libor6m"}
    assert (df["Amount"] != 0).all()
    assert crif_margin(df, OWN) == pytest.approx(synthetic_im(TRADES, positions, MKT, OWN)["central"], abs=1e-6)
    assert ladder_of(df[df["TradeID"].isin(["A", "B"])]) == pytest.approx(ladder(TRADES, MKT))


def test_a_blank_direction_is_left_out_and_named():
    df, left_out = crif([], [position(name="Q", dv01=1000.0, maturity=5.0, side=None)], MKT, OWN)
    assert df.empty and left_out == ["Q"]


def test_explain_is_exact_for_a_small_move_and_shows_convexity_for_a_large_one():
    small = explain(TRADES, MKT, np.full(12, 0.01))
    assert small["unexplained"] == pytest.approx(0, abs=1e-3 * abs(small["revalued"]))
    large = explain(TRADES, MKT, np.full(12, 100.0))
    assert abs(large["unexplained"]) > abs(small["unexplained"]) * 1e4
