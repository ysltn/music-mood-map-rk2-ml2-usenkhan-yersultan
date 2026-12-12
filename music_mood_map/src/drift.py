"""Stage 4: drift checks. PSI and KS test per feature."""
import numpy as np
import pandas as pd
from scipy import stats


def psi(reference, current, bins=10):
    """Population Stability Index. Bins come from the reference quantiles.
    Rule of thumb: <0.1 fine, 0.1-0.25 watch, >0.25 real shift."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(reference, edges)[0] / len(reference)
    cur_p = np.histogram(current, edges)[0] / len(current)
    ref_p, cur_p = np.clip(ref_p, 1e-4, None), np.clip(cur_p, 1e-4, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def drift_report(ref_df, cur_df, features, psi_limit=0.25, ks_alpha=0.01):
    rows = []
    for f in features:
        ks = stats.ks_2samp(ref_df[f], cur_df[f])
        p = psi(ref_df[f], cur_df[f])
        rows.append({"feature": f, "psi": p, "ks_stat": ks.statistic,
                     "ks_pvalue": ks.pvalue,
                     "drift": bool(p > psi_limit or ks.pvalue < ks_alpha)})
    return pd.DataFrame(rows)


def simulate_new_releases(df, features, share=0.3, seed=0):
    """Pretend a wave of new releases arrives: more energetic, faster,
    more electronic-sounding. 'share' of the batch is shifted."""
    rng = np.random.default_rng(seed)
    out = df.sample(len(df), replace=True, random_state=seed).copy()
    m = rng.random(len(out)) < share
    out.loc[m, "energy"] = np.clip(out.loc[m, "energy"] + 0.2, 0, 1)
    out.loc[m, "acousticness"] = np.clip(out.loc[m, "acousticness"] - 0.2, 0, 1)
    out.loc[m, "tempo"] = out.loc[m, "tempo"] * 1.12
    out.loc[m, "danceability"] = np.clip(out.loc[m, "danceability"] + 0.1, 0, 1)
    return out
