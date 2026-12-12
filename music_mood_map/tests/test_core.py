import numpy as np

from src.clustering import bootstrap_ari, null_model_scores, pick_k, score_k
from src.data import FEATURES, add_region
from src.drift import drift_report, psi, simulate_new_releases
from src.fairness import bootstrap_ci, dp_gap, eo_gap, gini, group_thresholds_predict
from src.prep import Prep


def test_clean_adds_columns(fake_df):
    assert {"log_listens", "pop_tier", "is_hit"} <= set(fake_df.columns)
    assert fake_df[FEATURES].isna().sum().sum() == 0


def test_prep_roundtrip(fake_df):
    p = Prep()
    Z = p.fit_transform(fake_df[FEATURES].values)
    assert abs(Z.mean()) < 1e-6
    back = p.inverse(Z)
    assert np.allclose(back, fake_df[FEATURES].values, atol=1e-6)


def test_region_labels(fake_df):
    regions = set(add_region(fake_df)["region"])
    assert "Unknown" in regions and "Europe" in regions


def test_psi_same_data_is_small():
    x = np.random.default_rng(0).normal(size=5000)
    y = np.random.default_rng(1).normal(size=5000)
    assert psi(x, y) < 0.05


def test_psi_sees_a_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x + 1.0) > 0.25


def test_drift_report_flags_shifted_features(fake_df):
    new = simulate_new_releases(fake_df, FEATURES, share=0.6)
    rep = drift_report(fake_df, new, FEATURES).set_index("feature")
    assert rep.loc["tempo", "drift"]
    assert not rep.loc["liveness", "drift"]


def test_gaps_on_toy_data():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    pred = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    g = np.array(["a"] * 4 + ["b"] * 4)
    assert dp_gap(pred, g) == 1.0
    assert eo_gap(y, pred, g) == 1.0


def test_mitigation_closes_the_gap():
    rng = np.random.default_rng(0)
    g = np.array(["a"] * 500 + ["b"] * 500)
    score = np.concatenate([rng.normal(0.6, 0.1, 500), rng.normal(0.4, 0.1, 500)])
    before = dp_gap(group_thresholds_predict(score, g, 0.0, 0.5), g)
    after = dp_gap(group_thresholds_predict(score, g, 1.0, 0.5), g)
    assert after < before and after < 0.05


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    pred, g = rng.integers(0, 2, 400), rng.choice(["a", "b"], 400)
    est, lo, hi = bootstrap_ci(dp_gap, n_boot=100, pred=pred, group=g)
    assert lo <= est <= hi


def test_gini_extremes():
    assert gini(np.ones(100)) < 1e-9
    assert gini(np.r_[np.zeros(99), 1.0]) > 0.95


def test_clustering_helpers_run(fake_df):
    Z = Prep().fit_transform(fake_df[FEATURES].values)
    table = score_k(Z, [2, 3, 4])
    k, votes = pick_k(table)
    assert k in (2, 3, 4) and len(votes) == 4
    ari = bootstrap_ari(Z, 3, n_boot=3)
    assert ari.shape == (3,) and ari.max() <= 1
    assert len(null_model_scores(Z, [2, 3], kind="gaussian")) == 2
