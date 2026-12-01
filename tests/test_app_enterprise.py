"""The five steps of app_enterprise.py, walked through with the demo data."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def button(at, label):
    return next(b for b in at.button if b.label == label)


def downloads(at):
    return [d.proto.label for d in at.get("download_button")]


@pytest.fixture(scope="module")
def walk():
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app_enterprise.py"), default_timeout=600).run()
    seen = {"locked": [button(at, f"{i}. {n}").disabled for i, n in enumerate(["Data", "Check", "Run", "Results", "Exports"], 1)]}
    button(at, "Use the demo data instead").click().run()
    button(at, "Next: check").click().run()
    seen["check"] = [s.value for s in at.success]
    button(at, "Next: run").click().run()
    at.segmented_control[0].set_value("Quick").run()
    button(at, "Run").click().run()
    seen["results"] = (list(at.exception), [m.label for m in at.metric], downloads(at), [t.label for t in at.tabs])
    button(at, "Next: exports").click().run()
    seen["exports"] = (list(at.exception), downloads(at))
    return seen


def test_steps_open_in_order(walk):
    assert walk["locked"] == [False, True, True, True, True]
    assert walk["check"] and "read correctly" in walk["check"][0]


def test_results_carry_their_python_code(walk):
    exceptions, metrics, codes, tabs = walk["results"]
    assert not exceptions
    assert metrics[:3] == ["Mark-to-market", "Total XVA", "Adjusted value"] and "Initial margin, central" in metrics
    assert tabs == ["XVA", "P&L explain", "Counterparties", "Initial margin", "Capital", "Stress", "Sensitivities", "Controls"]
    assert codes.count("Download the Python code") == 4  # XVA, margin, capital, stress (sensitivities not ticked)


def test_exports(walk):
    exceptions, labels = walk["exports"]
    assert not exceptions
    assert {"Results workbook (Excel)", "One-page report (HTML, print to PDF)", "CRIF-style file (CSV)",
            "Inputs of this run (Excel)", "Python code of the whole run"} <= set(labels)


def test_public_entry_opens_on_the_desk_and_keeps_both_tabs_apart():
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=600).run()
    assert not at.exception
    button(at, "Use the demo data instead").click().run()
    at.switch_page("app_workstation.py").run()  # same session: the two pages must not read each other's state
    assert not at.exception
    at.switch_page("app_enterprise.py").run()
    assert not at.exception and button(at, "Next: check")
