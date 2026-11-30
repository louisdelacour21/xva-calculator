"""The Python behind a result, as a zip anyone can rerun: the engine as it ran, the inputs, a script, the expected figures.

    python run.py      # recomputes, writes the outputs, says whether the figures match the app's
"""
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .pipeline import engine_hash, headline, run_id

ENGINE = Path(__file__).resolve().parent
MARKET = ENGINE.parents[1] / "market"  # read by the engine at run time: ECB history, IM parameters, spreads

# per analysis: the lines of run.py that compute it, and how to get {figure: value} from what they return
STEPS = {
    "xva": ("r = run(cfg)\n"
            "Path('results.xlsx').write_bytes(results_workbook(r))  # every table the app shows\n"
            "figures = headline(r)"),
    "margin": ("r = run(cfg)\n"
               "im = r['im']\n"
               "im['crif'].to_csv('crif.csv', index=False)\n"
               "figures = {'IM central': im['central'], 'IM low': im['low'], 'IM high': im['high'],\n"
               "           'MVA central': im['mva']['central'], 'CRIF margin': im['crif margin']}"),
    "capital": ("r = run(cfg)\n"
                "figures = {k: float(v) for k, v in r['capital'].items()}\n"
                "pd.Series(figures).to_csv('capital.csv', header=['value'])"),
    "stress": ("table = stress_table(cfg, extra['scenarios'])\n"
               "table.to_csv('stress.csv', index=False)\n"
               "figures = {f\"{s}: total XVA\": v for s, v in zip(table['scenario'], table['Total XVA'])}"),
    "sensitivities": ("table = sensitivity_table(cfg, extra['paths'])\n"
                      "table.to_csv('sensitivities.csv', index=False)\n"
                      "figures = {f\"{b}: total XVA\": v for b, v in zip(table['bump'], table['Total XVA'])}"),
}

TITLES = {"xva": "XVA of the netting set", "margin": "Synthetic initial margin and its CRIF-style file",
          "capital": "SA-CCR and BA-CVA capital", "stress": "Stress scenarios, full revaluation",
          "sensitivities": "XVA sensitivities per pillar"}

SCRIPT = '''"""{title}: recomputes the result the XVA app showed, from the same inputs and the same engine.

Run ID {run_id}, engine {engine}, exported {stamp} UTC.

    pip install -r requirements.txt
    python run.py
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from xva.pipeline import headline, results_workbook, run, sensitivity_table, stress_table  # noqa: E402

here = Path(__file__).parent
cfg = json.loads((here / "inputs.json").read_text(encoding="utf-8"))
extra = json.loads((here / "extra.json").read_text(encoding="utf-8"))

{step}

expected = json.loads((here / "expected.json").read_text(encoding="utf-8"))
worst = 0
for name, want in expected.items():
    got = figures[name]
    ok = math.isclose(got, want, rel_tol=1e-6, abs_tol=0.01)
    worst += not ok
    print(f"{{'same' if ok else 'DIFFERENT':9}}  {{name:40}}  {{got:>18,.2f}}  (app: {{want:,.2f}})")
print("All figures match the app." if not worst else f"{{worst}} figure(s) differ from the app.")
sys.exit(1 if worst else 0)
'''

REQUIREMENTS = "numpy\npandas\nscipy\npyyaml\nopenpyxl\n"


def figures(analysis: str, result, extra: dict | None = None) -> dict:
    """The figures the app shows for this analysis, the same way run.py computes them."""
    if analysis == "xva":
        return headline(result)
    if analysis == "margin":
        im = result["im"]
        return {"IM central": im["central"], "IM low": im["low"], "IM high": im["high"],
                "MVA central": im["mva"]["central"], "CRIF margin": im["crif margin"]}
    if analysis == "capital":
        return {k: float(v) for k, v in result["capital"].items()}
    if analysis == "stress":
        return {f"{s}: total XVA": v for s, v in zip(result["scenario"], result["Total XVA"])}
    if analysis == "sensitivities":
        return {f"{b}: total XVA": v for b, v in zip(result["bump"], result["Total XVA"])}
    raise ValueError(f"unknown analysis {analysis!r}")


def bundle(analysis: str, cfg: dict, result, extra: dict | None = None) -> bytes:
    """Zip of run.py, inputs.json, extra.json, expected.json, requirements.txt, src/xva and market/.

    result: what the app computed (run() for xva, margin, capital; the table for stress and sensitivities)."""
    extra = extra or {}
    expected = {k: float(v) for k, v in figures(analysis, result, extra).items()}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    script = SCRIPT.format(title=TITLES[analysis], run_id=run_id(cfg), engine=engine_hash(), stamp=stamp, step=STEPS[analysis])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("run.py", script)
        z.writestr("inputs.json", json.dumps(cfg, indent=1))
        z.writestr("extra.json", json.dumps(extra, indent=1))
        z.writestr("expected.json", json.dumps(expected, indent=1))
        z.writestr("requirements.txt", REQUIREMENTS)
        for f in sorted(ENGINE.glob("*.py")):
            z.write(f, f"src/xva/{f.name}")
        for f in sorted(p for p in MARKET.rglob("*") if p.is_file()):
            z.write(f, f"market/{f.relative_to(MARKET).as_posix()}")
    return buf.getvalue()
