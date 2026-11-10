# AI-assisted review — maths and market conventions

Date: 2026-11-10. Commit reviewed: `47490ba`. Scope: items 1 to 7 of the review brief (model, products, exposure,
XVA, capital, initial margin, validation report). Read-only: no code was changed.

This is an **AI-assisted review**. The reviewer is an AI model of the same family as the one that helped write the
code, so it is not an independent third-party review.

Method: every formula re-derived from its definition and compared with the code; regulatory constants compared
with the BCBS text; the test suite run (`python -m pytest -q`: 161 passed, 131 s); a few numbers recomputed
(10,000 paths, seed 0).

## Summary

| # | Finding | Severity |
|---|---------|----------|
| E1 | `backtest_pit` crashes on the full ECB history, so the validation report cannot be regenerated | error (code) |
| E2 | README says the CVA gap under P is "about as much" as the σ gap (−31%); the measured CVA gap is −23.5% | error (text) |
| D1 | FCA and MVA used the liquidity basis ℓ, not the full funding spread: FCA was about 5 times lower than with s_F | decided 2026-11-10: full s_F on FCA and MVA, ℓ kept on FBA |
| D2 | The P/Q gap compares a measured σ(P) with **synthetic** swaption vols: the size of the gap is a choice, not a measure | to discuss |
| D3 | PIT backtest: the reading "fat tails" is not what the numbers show for the outright swaps; drift is not mentioned | to discuss |
| D4 | Fixed-leg and CDS day counts are ACT/365F everywhere (market: ACT/360 or 30/360) | to discuss |
| M1–M5 | Five minor points (EEPE start, a standard error, MPoR floor, a comment, a README line) | minor |

Everything else checked is correct, including the MAR50 risk weights that had been copied from memory.

## 1. Hull-White 1F (`src/xva/hw1f.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| B(t,T), V(t,T), P(t,T \| x) | OK | `hw1f.py:16-26`; matches the x + φ form: P = P0(T)/P0(t) · exp(−B·x + ½[V(t,T) − V(0,T) + V(0,t)]) | none |
| Exact simulation of (x, ∫x) | OK | `hw1f.py:28-58`; var x = σ²(1−e^{−2aΔ})/(2a), var ∫x = V(0,Δ), cov = σ²(1−e^{−aΔ})²/(2a²); D = P0·exp(−I − V/2). Run control "E[D(t)] against the curve" passes | none |
| Zero-coupon bond put, Jamshidian | OK | `hw1f.py:60-78`; the decomposition stays valid with the negative first coupon because the sum is monotone in x | none |
| `swap_coupons` with the 6M/€STR basis | OK | `hw1f.py:81-99`; coupon 1 − β at intermediate float dates, 1 at the last, K/freq at fixed dates | regular schedules are a marked shortcut (item 8) |
| Calibration under Q | OK | Bachelier ATM inversion, a = 0.03 fixed, one σ; fit error is a run control (limit 5 bp) | none |
| Calibration under P | OK | `hw1f.py:130-136`; σ·B(τ)/τ against the standard deviation of zero-rate changes, closed-form least squares | none |
| P/Q gap of −31%: plausible or artefact? | **to discuss (D2)** | σ(P) = 58.3 bp is measured (ECB AAA, 2025-10-01 to 2026-10-29, 276 days). σ(Q) = 83.9 bp comes from **synthetic** vols (`market/swaption_vols.yaml`, 71–77 bp). Same estimator on each calendar year gives 33 bp (2018) to 111 bp (2022), so 83.9 bp is inside the historical range and the sign is the usual one, but the −31% is fixed by the vol level typed in the file | README: say that the gap illustrates the method and is not a measured vol premium (lines 103, 252-253) |
| README line 103: "a CVA calibrated on history would be understated by about as much" | **error (E2)** | `report/pq_study.csv` and README line 247: CVA under P = **−23.5%**, not −31%. −31% is the σ gap; CVA is not linear in σ | README line 103: replace by "−23.5% on the CVA" |

Note for the wording: σ is the same under P and Q (Girsanov changes the drift only). The gap is implied against
realised volatility, not a change of measure.

## 2. Products (`src/xva/products.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| OIS coupon in progress, redone from zero | OK | Period [s, e], s < t < e. Pay-off at e: D_s/D_e − 1 (compounded €STR, D = discount factor on the path, D_e ≤ D_s). Value at t: E_t[(D_e/D_t)(D_s/D_e − 1)] = D_s/D_t − E_t[D_e/D_t]; D_s/D_t is known at t and E_t[D_e/D_t] = P(t,e). Result **D_s/D_t − P(t,e)**, as in `products.py:117-119` | none |
| IRS coupon in progress | OK | (β/P(s,e) − 1)·P(t,e), `products.py:113-116` | none |
| Future float periods | OK | β·P(t,s) − P(t,e) | none |
| Seasoned trades (s < 0) | OK | `products.py:105-111`; today's rate if no fixing is given (documented) | none |
| Martingale check | OK | run control "E[D(t)·V(t)] against the PV of later flows" within 4 SE | none |
| Fixed-leg accrual | **to discuss (D4)** | Year fractions are ACT/365F for every leg. Market: €STR OIS fixed leg ACT/360, IRS fixed leg 30/360. A market OIS rate typed as K is misread by 365/360 − 1 = 1.4% of the rate (about 4 bp at 3%). No effect on trades struck at the model's own par rate (the demo) | state it in the README assumptions, or add a day-count factor per leg with item 8 |

## 3. Exposure (`src/xva/exposure.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| Collateral: thresholds, MTA added to the threshold, MPoR lag | OK | `exposure.py:39-44`; MTA shortcut marked in the code | none |
| EE, NEE, PFE | OK | definitions and discounting consistent with `xva.py` | none |
| EEPE | minor (M1) | `exposure.py:49-56`: the running maximum starts at the first grid date, not at today's exposure (CRE53). Demo: unchanged (EEPE 6,200,911 without CSA, 5,324,752 with, same with E0, since E0 = 5,088,036 is below the first EE) | start the running maximum from max(V0, 0); add a test with a portfolio whose EE falls from t = 0 |
| `SE_EE*` | minor (M2) | `exposure.py:54`: std/√n ignores the antithetic pairs; `xva.std_error` does it correctly | call `std_error` |

## 4. XVA (`src/xva/xva.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| CDS bootstrap (MidPoint) | OK | `xva.py:42-51`; the run control reprices every spread within 0.01 bp | none |
| CDS premium accrual | to discuss (D4) | ACT/365F instead of ACT/360: hazard rates about 1.4% too high (relative) | same note as D4 |
| CVA, DVA: formulas, signs, first-to-default | OK | CVA = (1−R_C) Σ EE*(t_i)·S_B(t_{i−1})·ΔPD_C; DVA symmetric with NEE; discounting inside EE* | none |
| Adjusted value | OK | V − CVA + DVA − FCA + FBA | none |
| DVA/FBA double counting | OK | `xva.py:87-96`: FBA uses ℓ = max(s_F − (1−R_B)λ_B, 0), which removes the part already in the DVA | none |
| **FCA with the same weight ℓ** | **to discuss (D1)** | `xva.py:87-96`, README lines 137-138. Removing the overlap justifies ℓ on the **benefit** side. On the cost side, common desk practice charges the full funding spread s_F. Using ℓ on the FCA is a known position (the bank's own default cancels its funding cost) but the README does not state it. Effect (10,000 paths, seed 0): FCA without CSA **80.7 k€ with ℓ, 397.9 k€ with s_F**; with CSA **57.0 k€, 272.8 k€** | choose and write the choice: either FCA with s_F (changes the published FCA, total XVA and pre-trade price, see table below), or keep ℓ and cite the position in the README |
| ℓ floored at 0 at the long end | to discuss (D1) | bank CDS reaches 85 bp, (1−R)λ exceeds s_F = 90 bp at long tenors, so ℓ goes from 45 bp to 0. A funding spread below the CDS spread is unusual; inputs are synthetic | raise the synthetic funding curve or say so |
| Euler allocation | OK | sum of contributions = uncollateralised CVA (run control, 0.01 EUR) | none |
| MVA | to discuss (D1) | `xva.py:127-131` uses the FCA weights (ℓ) | follows the FCA decision |
| KVA | OK | hurdle × discounted capital profile × survival | none |

## 5. Risk and capital (`src/xva/risk.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| Deltas and vega with common random numbers | OK | `risk.py:39-65`; triangles sum to the parallel bump; σ recalibrated on each bump | none |
| CS01 | OK | `risk.py:68-75`; exposures reused, credit re-bootstrapped | none |
| SA-CCR, interest rates | OK | `risk.py:80-119` against CRE52: SF 0.5%, α 1.4, multiplier floor 5%, SD formula, buckets < 1 / 1–5 / > 5 years, 1.4 / 1.4 / 0.6 aggregation, unmargined MF √min(M,1) floored at 10/250, margined MF 1.5√(MPoR/250), RC margined max(V−C, TH+MTA−NICA, 0), cap by the unmargined EAD | none |
| Margined MPoR floor | minor (M3) | `inputs.py:48` accepts `mpor_days` from 0; CRE52.50 sets a floor of 10 business days for non-cleared margined sets. Below 10 the EAD is understated | floor at 10 inside `sa_ccr` (the exposure simulation may keep the typed value) + test |
| **MAR50 risk weights copied from memory** | **OK** | `risk.py:125-127` against MAR50.16, table 1 (BCBS text read on bis.org): sovereign 0.5% / 2.0%, financial 5.0% / 12.0%, industrial 3.0% / 7.0%, other 5.0% / 12.0%. All four match, paragraph number correct | none (four other sectors of the table are not offered: fine) |
| Reduced BA-CVA | OK | `risk.py:135-143`: DS = 0.65, ρ = 0.5, α = 1.4, DF = (1 − e^{−0.05M})/(0.05M) (MAR50.14-15). The formulas are images on bis.org and could not be read by the tool: the constants were confirmed from the text, the formula shape from memory | have a human compare the two formulas with the PDF once |
| `effective_maturity` | minor (M4) | `risk.py:130-132`: the comment calls the notional-weighted maturity a shortcut; for a netting set it is the rule (MAR50.15 refers to CRE32.46-54, without the five-year cap; the code applies no cap: correct). CRE32 itself was not read, so the 1-year floor is taken from memory | fix the comment |

## 6. Initial margin, MVA, KVA (`src/xva/initial_margin.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| Label "not ISDA SIMM®" | OK | module docstring, `pipeline.IM_LABEL`, README: "Synthetic SIMM-style initial margin, not ISDA SIMM®, no affiliation", used consistently | none |
| No ISDA table in the repository | OK | `market/im_params.csv` header: own calibration on ECB AAA 10-day moves, 2004-2026; weights (48–50 bp at the short end) and correlations are computed, not copied | none |
| Structure | OK | delta margin √(Σ ρ·WS·WS) with a concentration threshold; schedule fallback is the public BCBS-IOSCO grid | none |
| Run controls | OK | lowest eigenvalue of ρ, exceedance rate on the calibration sample | none |

## 7. Validation report (`report/`, `src/xva/validation.py`)

| Point checked | Verdict | Evidence | Action |
|---|---|---|---|
| **The backtest can be re-run** | **error (E1)** | `products.py` `swap()` rounds the start to 12 decimals; `validation.py:104-105` values at the unrounded h. When round(h, 12) < h the first period looks "in progress" and `value` calls `state`, which is `None`: `TypeError`. `backtest_pit(full_history().iloc[:300], {"1 month": 21})` crashes; 61 of the 257 one-month windows are affected. The published `backtest_pit.csv` (257 windows) predates the rounding. No test runs `backtest_pit` on real dates | test: `backtest_pit` on the first 300 rows of the history; fix: `h = round(h, 12)` at the top of `pit`; then regenerate the report and compare with the published table |
| Convergence | OK | slope −0.504 (theory −0.5) | none |
| EE against swaption price | OK | gap 0.46 bp below its standard error 0.87 bp | none |
| KS table and power flags | OK | README table = `backtest_pit.csv`; low-power rows flagged "indicative" | none |
| Reading "fat tails" (outright swaps, 1 month) | **to discuss (D3)** | Recomputed on the 257 one-month windows: the normal scores of the PIT have a standard deviation of **1.28** (payer 5Y) and **1.45** (receiver 10Y); 6.2% / 5.4% and 9.7% / 8.6% of PIT fall below 2.5% / above 97.5%. Once centred and rescaled, KS no longer rejects (p = 0.67 and 0.25), excess kurtosis 0.48 and −0.02. So the rejection is a **dispersion understated by 30–45%** (rolling one-year σ reacting late), with a Gaussian shape not rejected. "Fat tails" is not shown by this test | README lines 255-275: write "dispersion understated" and give the 1.28 / 1.45; keep "fat tails" only with a dedicated statistic |
| Drift | to discuss (D3) | The simulation uses the risk-neutral drift (forwards); realised moves are under P. The PIT therefore tests drift and volatility together. Mean normal score −0.12 / +0.12: small, but not mentioned | add one sentence |
| Steepener rejected because one factor | OK | 81% of PIT outside [2.5%, 97.5%]; still rejected after centring and rescaling (p = 0) | none |

## Status (2026-11-10, after the review)

Done, each with a test that failed before the fix: E1 (`test_pit_runs_when_the_horizon_does_not_round_down`),
M1 (`test_eepe_starts_from_today_s_exposure`), M3 (`test_sa_ccr_margin_period_floored_at_ten_days`).
M2: the two unused `SE_EE*` / `SE_NEE*` outputs were removed. M4: comment fixed. README: E2, D2, D3, D4, M5.
After E1 the full backtest runs again and reproduces the published KS table to four decimals (257 / 85 / 21 windows):
no published figure changed.

D1, decided by the owner on 2026-11-10: FCA and MVA are charged at the full funding spread s_F, FBA keeps ℓ
(`xva.weights`; `test_limit_cases` and `test_mva_and_kva_by_hand` failed before the change). The published figures
that moved are in the table below.

`report/validation.html` and `.pdf` were brought in line on 2026-11-10 (FCA column, backtest and P/Q wording,
test count, MAR50 risk weights, review status); the figures and CSV files were not regenerated, none of them moved.

Open: the online demo is not redeployed; item 8 (TARGET2 schedules).

## Proposed corrections

1. **E1** — test + one-line fix in `pit`, regenerate the validation report.
2. **E2** — README line 103: −23.5% on the CVA.
3. **D1** — done: FCA and MVA at the full funding spread.
4. **D2, D3** — README wording (synthetic vols; dispersion and drift in the backtest reading).
5. **D4** — one line in the README assumptions (day counts), or day-count factors with the TARGET2 schedules.
6. **M1–M4** — EEPE start, `SE_EE*`, MPoR floor in SA-CCR, `effective_maturity` comment.
7. **M5** — README lines 74-75: "self-review… independent review still to do" becomes "AI-assisted review, see REVIEW.md".
8. Afterwards only: TARGET2 schedules from project 09 in `swap_coupons` (item 8).

## Published figures that changed

| Figure | Where | Old | New | Cause |
|---|---|---|---|---|
| CVA gap under P quoted next to σ | README line 103 | "about as much" as −31% | −23.5% | E2 |
| FCA, no CSA | README XVA table, demo, validation report | 81.2 k€ | 401.7 k€ | D1 |
| FCA, with CSA | same | 57.0 k€ | 272.8 k€ | D1 |
| Adjusted value, no CSA | README XVA table | 4,609.1 k€ | 4,288.6 k€ | D1 |
| Adjusted value, with CSA | README XVA table, demo | 4,767.7 k€ | 4,551.9 k€ | D1 |
| Total XVA, with CSA | demo app | 320.4 k€ | 536.1 k€ | D1 |
| MVA (central) | README, demo app | 95.5 k€ | 406.2 k€ | D1 |
| XVA including MVA and KVA | README, demo app | 1,415.0 k€ | 1,941.5 k€ | D1 |
| Pre-trade ΔXVA and charge | demo app only (the README quotes ΔCVA, unchanged) | ℓ on ΔFCA | s_F on ΔFCA | D1 |
| KS table | README, `backtest_pit.csv`, PDF | 257 / 85 / 21 windows | unchanged (re-run after E1, identical to four decimals) | E1 |

The other corrections (M1, M2, M3 on the demo portfolio with 10-day MPoR) do not move any published number.

## Not checked

- The no-CSA CVA is 659.7 k€ on the demo grid (with the margin-period nodes) and 653.0 k€ on the convergence grid
  (without them): both published, both reproduced; the gap is the grid, within about two standard errors.
- The Streamlit app and `inputs.py` beyond the bounds of `mpor_days`.
- CRE32 was not read; the MAR50 formulas are images on bis.org (see section 5).
