"""The downloadable code reruns outside the app and finds the app's figures."""
import io
import subprocess
import sys
import zipfile

import pytest

from xva.bundle import bundle
from xva.inputs import build_config, default_settings, default_tables
from xva.pipeline import run, stress_table


@pytest.fixture(scope="module")
def cfg():
    return build_config(default_tables(), default_settings() | {"paths": 400})


def rerun(zipped: bytes, where) -> subprocess.CompletedProcess:
    zipfile.ZipFile(io.BytesIO(zipped)).extractall(where)
    return subprocess.run([sys.executable, "run.py"], cwd=where, capture_output=True, text=True, timeout=600)


def test_xva_bundle_reruns_and_matches(cfg, tmp_path):
    done = rerun(bundle("xva", cfg, run(cfg)), tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "All figures match the app." in done.stdout
    assert (tmp_path / "results.xlsx").exists() and (tmp_path / "market" / "im_params.csv").exists()


def test_stress_bundle_flags_a_different_figure(cfg, tmp_path):
    scenarios = [{"name": "Rates +100bp", "rates_bp": 100, "vol": 1.0, "counterparty": 1.0, "bank": 1.0}]
    table = stress_table(cfg, scenarios)
    table.loc[1, "Total XVA"] += 1_000  # pretend the app showed something else
    done = rerun(bundle("stress", cfg, table, {"scenarios": scenarios}), tmp_path)
    assert done.returncode == 1 and "DIFFERENT" in done.stdout and "Rates +100bp" in done.stdout
