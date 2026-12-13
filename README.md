# Label Construction and the Measured Value of Nonlinear Models: Evidence from Bank Failure Prediction

**Working paper (2026)** · Hari Samhita Pasupuleti · VIT Chennai

Flexible models like gradient boosting often score higher than logistic regression on early-warning tasks. This project asks **why**. Is the model finding real nonlinear structure in the data, or is it just learning the rule that was used to build the label?

## The question

Bank failures are rare. The FDIC recorded **zero** insured commercial bank failures in 2005 and 2006, so researchers usually *construct* a distress label by putting thresholds on balance-sheet ratios (for example, "liquidity fell AND loan-to-deposit rose"). The catch is that those same ratios are then used as predictors.

A tree model can reproduce a threshold-AND-threshold rule almost exactly, while an additive logit can't. So a higher AUC on a constructed label might only mean that the model recovered the labelling rule.

**Design:** keep the sample, predictors, models, CV folds and metrics fixed, and change **only the outcome**:
1. **Constructed stress indicator**: a bank is flagged when 2 of 3 conditions hold (liquidity drop, loan-to-deposit rise, deposit outflow), each gated on the starting level, with thresholds frozen on the training window
2. **Actual FDIC failure**, 2008–2010, linked from FDIC BankFind to the Call Reports through CERT ↔ RSSD

## Data

- **FFIEC Call Reports**, US commercial banks, 2001Q1–2009Q4: 288,506 bank-quarters, 9,830 institutions
- Schedules RC, RC-B, RC-C, RC-R, RI, RC-N, RC-E. RCON is used where available and RCFD otherwise (never summed). Year-to-date RIAD values are de-cumulated to quarters. Ratios are winsorised at 1/99.
- **Main analysis cross-section:** 7,760 banks observed at 2006Q4, with 228 constructed-stress events (2.94%) and 275 failures (3.54%)
- Non-performing loan ratio built from 14 RC-N loan categories, deduplicated for the 2007 mnemonic change and checked against the published FDIC aggregate (0.59% vs ~0.7% at end-2006, 4.87% vs ~5.0% at end-2009)

## Models (same 7 inputs for all of them)

| Model | What it allows |
|---|---|
| Additive logit | liquidity, loan-to-deposit, log size |
| Extended logit | + 2 interactions + 2 squared terms |
| Random forest | unrestricted |
| Histogram gradient boosting | unrestricted |

**Evaluation:** 5-fold **nested** CV (tree hyperparameters tuned inside each training fold), averaged over 5 seeds, plus DeLong tests for correlated AUCs, average precision, partial AUC at FPR < 5/10/20%, failures caught within a fixed exam budget, and calibration slope.

## Results

| Model | AUC: constructed label | AUC: FDIC failure |
|---|---:|---:|
| Additive logit | 0.677 | 0.751 |
| Extended logit | 0.703 | 0.753 |
| Random forest | 0.702 | 0.754 |
| Gradient boosting | 0.700 | 0.759 |

- **Constructed label:** relaxing additivity adds 2–6 AUC points, and the difference is significant at all 4 pre-crisis measurement dates
- **Real failure:** **no significant gain** at any stage (e.g. extended vs additive logit: ΔAUC +0.0016, p = 0.447). The result holds across 4 measurement dates, 3 failure definitions and the low-false-positive region. A power check shows the test would have caught an effect of the constructed-label size (Z ≈ 4.5–6.9).
- **Why the two differ:** the boosted model's fitted surface on the constructed label shows a sharp step at a liquidity ratio of **0.3769**, against the label's frozen threshold of **0.3772**. The model learned the labelling rule. On real failure the surface is smooth.

## Reproduction status (code in this repo)

The original analysis code was lost, so `run.py` is a re-implementation from the paper's methodology, run on the public FFIEC and FDIC data (2001Q1–2007Q1; 2005Q2 still missing). Outputs are in `results/`.

| | Paper | This code |
|---|---|---|
| Analysis sample / failures | 7,760 / 275 | 7,760 / 275 ✅ |
| Univariate AUCs, FDIC failure (Table 4) | e.g. brokered 0.7569, LTD 0.7137 | 0.7569, 0.7137 ✅ |
| FDIC failure: flexible vs additive logit | no significant gain | no significant gain (GB +0.009, p = 0.19) ✅ |
| Constructed label: extended vs additive logit | +0.026, p = 0.003 | −0.003, p = 0.65 ❌ |
| Stress events | 228 | 240 |

The failure-side results reproduce. The constructed-label side doesn't yet. The paper's label description leaves some choices open (threshold window, deposit-base measure), and this re-implementation's label differs slightly (240 vs 228 events). This is being pinned down.

## Other findings

- **Balance-sheet composition predicts failure early.** Liquidity, loan-to-deposit and size reach AUC 0.751 two to four years before resolution, and 0.798 with asset quality, capital and brokered deposits added.
- **The unweighted capital ratio doesn't give an early signal.** Tier 1 leverage has AUC 0.539 at 2006Q4 and only becomes informative once distress is already under way.
- **Seed variance matters.** Gradient boosting's out-of-fold AUC ranges from 0.739 to 0.765 across CV seeds. A single-seed "tail advantage" disappeared once seeds were averaged.

## Takeaway

Before crediting a model with discovering nonlinearity, check how the target was built. If the label is a function of the features, a flexible model can win just by reverse-engineering it.

## Reproduce

```
pip install -r requirements.txt
python run.py --ffiec data/ffiec/*.zip --failures data/fdic_failures.csv --date 2006-12-31 --out results
```

**Data (public):**
- FFIEC CDR → Bulk Data → *Call Reports – Single Period* (tab-delimited), one zip per quarter, covering 2001Q1 through the quarter after the measurement date
- FDIC BankFind → Bank Failures → CSV export (needs the CERT and failure date)

**Outputs** (`results/`): `table3_means.csv`, `table4_univariate.csv`, `table5_hierarchy.csv`, `table6_delong.csv`, `fig1_roc.png`, `fig2_surfaces.png`, out-of-fold predictions, and `report.json` (sample construction, frozen thresholds, modal hyperparameters, the largest liquidity step of the boosted surface).

```
src/ffiec.py     bulk-file loader: RCON-else-RCFD, YTD de-cumulation
src/dataset.py   ratios, frozen thresholds, constructed label, FDIC linkage, sample
src/models.py    model hierarchy, nested CV, DeLong, metrics
run.py           end-to-end reproduction
```

## Stack

Python · pandas · NumPy · scikit-learn (logit, RandomForest, HistGradientBoosting) · SciPy (DeLong test) · Matplotlib

## Contact

[LinkedIn](https://linkedin.com/in/harisamhita) · hari.samhita18@gmail.com
