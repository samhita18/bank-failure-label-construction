"""Model hierarchy, nested cross-validation and evaluation (Sections 3.5-3.6, 4.4)."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import BASE, EXTENDED

MODELS = ["Additive logit", "Extended logit", "Random forest", "Gradient boosting"]

RF_GRID = {"max_depth": [4, 8, None], "min_samples_leaf": [5, 25, 100]}
GB_GRID = {"max_depth": [3, None], "min_samples_leaf": [20, 80],
           "learning_rate": [0.05, 0.1], "max_iter": [100, 300]}


def _logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e10, max_iter=5000))


def nested_cv(X: pd.DataFrame, y: np.ndarray, seeds=(0, 1, 2, 3, 4), n_outer=5, n_inner=3,
              n_jobs=2, log=print):
    """Out-of-fold predictions for each model and seed. Tree hyperparameters are tuned
    inside each outer training fold only."""
    n = len(y)
    oof = {m: np.zeros((len(seeds), n)) for m in MODELS}
    chosen = {"Random forest": [], "Gradient boosting": []}
    for si, seed in enumerate(seeds):
        outer = StratifiedKFold(n_outer, shuffle=True, random_state=seed)
        for fi, (tr, te) in enumerate(outer.split(X, y)):
            Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y[tr]
            inner = StratifiedKFold(n_inner, shuffle=True, random_state=seed)
            oof["Additive logit"][si, te] = _logit().fit(Xtr[BASE], ytr).predict_proba(Xte[BASE])[:, 1]
            oof["Extended logit"][si, te] = _logit().fit(Xtr[EXTENDED], ytr).predict_proba(Xte[EXTENDED])[:, 1]
            rf = GridSearchCV(RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=n_jobs),
                              RF_GRID, cv=inner, scoring="roc_auc").fit(Xtr[EXTENDED], ytr)
            oof["Random forest"][si, te] = rf.predict_proba(Xte[EXTENDED])[:, 1]
            chosen["Random forest"].append(tuple(sorted(rf.best_params_.items())))
            gb = GridSearchCV(HistGradientBoostingClassifier(random_state=seed, early_stopping=False),
                              GB_GRID, cv=inner, scoring="roc_auc", n_jobs=n_jobs).fit(Xtr[EXTENDED], ytr)
            oof["Gradient boosting"][si, te] = gb.predict_proba(Xte[EXTENDED])[:, 1]
            chosen["Gradient boosting"].append(tuple(sorted(gb.best_params_.items())))
            log(f"    seed {seed} fold {fi + 1}/{n_outer} done")
    modal = {k: dict(Counter(v).most_common(1)[0][0]) for k, v in chosen.items()}
    return oof, modal


# ---------- DeLong test for correlated AUCs (Sun & Xu 2014 fast algorithm) ----------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def _delong_cov(preds, y):
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(p) for p in neg])
    tz = np.array([_midrank(np.r_[pos[r], neg[r]]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, s


def delong_test(y, p_a, p_b):
    """Returns (delta AUC = a - b, SE, Z, two-sided p)."""
    aucs, s = _delong_cov(np.vstack([p_a, p_b]), np.asarray(y).astype(int))
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    z = (aucs[0] - aucs[1]) / se
    return aucs[0] - aucs[1], se, z, 2 * stats.norm.sf(abs(z))


# ---------- metrics ----------
def calibration_slope(y, p):
    lo = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    lr = LogisticRegression(C=1e10, max_iter=5000).fit(lo.reshape(-1, 1), y)
    return float(lr.coef_[0, 0])


def capture_at_budget(y, p, k):
    return int(y[np.argsort(-p)[:k]].sum())


def evaluate(y, p):
    return {
        "AUC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Calib. slope": calibration_slope(y, p),
        "Recall @ 0.05": float((p[y == 1] >= 0.05).mean()),
        "pAUC FPR<5%": roc_auc_score(y, p, max_fpr=0.05),
        "pAUC FPR<10%": roc_auc_score(y, p, max_fpr=0.10),
        "pAUC FPR<20%": roc_auc_score(y, p, max_fpr=0.20),
        "Caught @100": capture_at_budget(y, p, 100),
        "Caught @250": capture_at_budget(y, p, 250),
        "Caught @500": capture_at_budget(y, p, 500),
    }


def paired_bootstrap_ap(y, p_a, p_b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0:
            continue
        d.append(average_precision_score(y[i], p_a[i]) - average_precision_score(y[i], p_b[i]))
    d = np.array(d)
    return float(average_precision_score(y, p_a) - average_precision_score(y, p_b)), np.percentile(d, [2.5, 97.5])
