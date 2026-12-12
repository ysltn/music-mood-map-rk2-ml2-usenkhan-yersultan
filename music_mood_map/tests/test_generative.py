import numpy as np

from src.generative import (
    frechet_distance,
    gan_sample,
    mode_collapse_test,
    nn_privacy,
    train_cwgan,
    train_vae,
    vae_interpolate,
    vae_latent,
    vae_sample,
)


def toy_data(n=600):
    rng = np.random.default_rng(0)
    a = rng.normal(-2, 0.5, (n // 2, 8))
    b = rng.normal(2, 0.5, (n // 2, 8))
    return np.vstack([a, b]), np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]


def test_vae_shapes():
    X, _ = toy_data()
    model, loss = train_vae(X, beta=1.0, epochs=3)
    assert vae_latent(model, X).shape == (600, 2)
    assert vae_sample(model, 50).shape == (50, 8)
    assert vae_interpolate(model, X[0], X[-1], steps=5).shape == (5, 8)
    assert loss["kl"] >= 0


def test_gan_runs_and_frechet_is_sane():
    X, y = toy_data()
    G = train_cwgan(X, y, n_cls=2, steps=30)
    fake = gan_sample(G, y, n_cls=2)
    assert fake.shape == X.shape
    assert frechet_distance(X, X + 0.0) < 1e-6
    assert abs(frechet_distance(X, X + 3.0) - 72) < 1e-3  # 8 dims * 3^2


def test_collapse_test_detects_collapse():
    X, _ = toy_data()
    collapsed = np.tile(X[:1], (600, 1)) + np.random.default_rng(1).normal(0, 0.01, (600, 8))
    bad = mode_collapse_test(X, collapsed, k=2)
    good = mode_collapse_test(X, X.copy(), k=2)
    assert bad["regions_covered"] < good["regions_covered"]
    assert bad["spread_ratio"] < 0.2


def test_privacy_flags_copies():
    X, _ = toy_data()
    train, test = X[::2], X[1::2]
    res, _, _ = nn_privacy(train.copy(), train, test)
    assert res["share_near_copies"] > 0.9
