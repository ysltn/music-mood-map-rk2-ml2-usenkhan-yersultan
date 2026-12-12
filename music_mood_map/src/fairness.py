"""Stage 3 helpers: fairness metrics with bootstrap intervals,
popularity-bias of the recommender, and the threshold mitigation."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------- group metrics
def selection_rates(pred, group):
    return pd.Series(pred).groupby(np.asarray(group)).mean()


def dp_gap(pred, group):
    """Demographic parity gap: biggest minus smallest selection rate."""
    r = selection_rates(pred, group)
    return float(r.max() - r.min())


def eo_gap(y, pred, group):
    """Equalized odds gap: the larger of the TPR gap and the FPR gap."""
    y, pred, group = np.asarray(y), np.asarray(pred), np.asarray(group)
    tprs, fprs = [], []
    for g in np.unique(group):
        m = group == g
        pos, neg = (y[m] == 1), (y[m] == 0)
        if pos.sum() > 0:
            tprs.append(pred[m][pos].mean())
        if neg.sum() > 0:
            fprs.append(pred[m][neg].mean())
    return float(max(max(tprs) - min(tprs), max(fprs) - min(fprs)))


def bootstrap_ci(fn, n_boot=500, seed=0, **arrays):
    """95% bootstrap interval of fn(**arrays). Rows are resampled together."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(arrays.values())))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(fn(**{k: np.asarray(v)[idx] for k, v in arrays.items()}))
    vals = np.array(vals)
    return float(fn(**arrays)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------- mitigation
def fit_group_thresholds(score, group, strength, base_thr):
    """One threshold per group, learned on some fit data.
    strength=0 keeps the global threshold for everybody,
    strength=1 makes every group get the overall selection rate."""
    score, group = np.asarray(score), np.asarray(group)
    pred = score >= base_thr
    overall = pred.mean()
    thr = {}
    for g in np.unique(group):
        m = group == g
        target = (1 - strength) * pred[m].mean() + strength * overall
        if strength == 0 or not 0 < target < 1:
            thr[g] = base_thr
        else:
            thr[g] = np.quantile(score[m], 1 - target)
    return thr


def apply_group_thresholds(score, group, thr, base_thr):
    t = np.array([thr.get(g, base_thr) for g in np.asarray(group)])
    return (np.asarray(score) >= t).astype(int)


def group_thresholds_predict(score, group, strength, base_thr):
    """Fit and apply on the same data (handy for small checks)."""
    thr = fit_group_thresholds(score, group, strength, base_thr)
    return apply_group_thresholds(score, group, thr, base_thr)


def tradeoff_curve(y, score, group, base_thr, fit_score, fit_group, strengths=None):
    """Thresholds are learned on (fit_score, fit_group) and evaluated on
    (score, group), so we do not tune on the test set."""
    if strengths is None:
        strengths = np.linspace(0, 1, 11)
    rows = []
    for s in strengths:
        thr = fit_group_thresholds(fit_score, fit_group, s, base_thr)
        pred = apply_group_thresholds(score, group, thr, base_thr)
        rows.append({"strength": s,
                     "balanced_accuracy": balanced_accuracy_score(y, pred),
                     "dp_gap": dp_gap(pred, group), "eo_gap": eo_gap(y, pred, group)})
    return pd.DataFrame(rows)


# ---------------------------------------------- clusters vs popularity
def eta_squared_kruskal(values, groups):
    """Kruskal-Wallis test and an effect size (epsilon squared).
    Effect size says HOW MUCH the groups differ, not only if they do."""
    values, groups = np.asarray(values), np.asarray(groups)
    parts = [values[groups == g] for g in np.unique(groups) if (groups == g).sum() > 1]
    h, p = stats.kruskal(*parts)
    n = len(values)
    eps2 = (h - len(parts) + 1) / (n - len(parts))
    return float(h), float(p), float(max(eps2, 0))


def cramers_v(a, b):
    tab = pd.crosstab(np.asarray(a), np.asarray(b))
    chi2 = stats.chi2_contingency(tab)[0]
    n = tab.values.sum()
    r, c = tab.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


# ---------------------------------------------- recommender bias
def recommend_neighbors(Z, k=10):
    """For each track find its k nearest tracks in sound space."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    return nn.kneighbors(Z)[1][:, 1:]


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def popularity_bias(neigh, log_listens, n_boot=300, seed=0):
    """Do the recommendations lean towards popular tracks?
    - lift: mean popularity of recommended tracks minus mean popularity of the
      query tracks (in log listens). 0 would mean no lean.
    - exposure: how many times each track shows up in someone's list.
      Spearman(exposure, popularity) and the Gini of exposure."""
    log_listens = np.asarray(log_listens)
    n = len(log_listens)
    rec_pop = log_listens[neigh].mean(1)
    lift = rec_pop - log_listens
    exposure = np.bincount(neigh.ravel(), minlength=n)
    rho = stats.spearmanr(exposure, log_listens)[0]
    rng = np.random.default_rng(seed)
    lifts = [lift[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return {"lift_mean": float(lift.mean()),
            "lift_ci": (float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))),
            "spearman_exposure_pop": float(rho),
            "gini_exposure": gini(exposure)}, exposure
