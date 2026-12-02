import numpy as np
import pytest

from xva.inputs import InputError, build_config, default_settings, default_tables, demo_book
from xva.pipeline import _xva_only, counterparty_book
from xva.proxy import credit_curve


def test_proxy_is_rating_times_sector_times_region():
    t, bbb, _ = credit_curve("BBB", "industrial", "Europe")
    _, asia, source = credit_curve("bbb+", "Other", "asia")
    assert np.allclose(asia, bbb * 1.10 * 1.15) and source.startswith("proxy BBB")


def test_quote_sets_the_5y_and_keeps_the_shape():
    t, bp, source = credit_curve("A", "financial", "Europe", 75)
    _, proxy, _ = credit_curve("A", "financial", "Europe")
    assert np.interp(5, t, bp) == pytest.approx(75) and np.allclose(bp / proxy, bp[0] / proxy[0])
    assert source == "quoted 5Y, proxy shape"


@pytest.mark.parametrize("args", [("Z", "industrial", "Europe"), ("BBB", "retail", "Europe"), ("BBB", "industrial", "Mars")])
def test_unknown_bucket_is_named(args):
    with pytest.raises(ValueError, match="is not one of"):
        credit_curve(*args)


def test_book_adds_up_and_the_demo_counterparty_matches_the_desk():
    s = default_settings() | {"paths": 400}
    df = counterparty_book(demo_book(), s)
    each, total = df.iloc[:-1], df.iloc[-1]
    assert len(each) == 4 and total["Counterparty"] == "Total"
    assert total["CVA"] == pytest.approx(each["CVA"].sum()) and each["Share of CVA (%)"].sum() == pytest.approx(100)
    a = each.set_index("Counterparty").loc["Counterparty A"]
    assert a["CVA"] == pytest.approx(_xva_only(build_config(default_tables(), s))["CVA"], rel=1e-9)


def test_book_errors_name_the_row():
    t = demo_book()
    t["counterparties"].loc[1, "rating"] = "ZZ"
    with pytest.raises(InputError) as e:
        counterparty_book(t, default_settings() | {"paths": 200})
    assert any(m.startswith("counterparties row 2: rating") for m in e.value.errors)
