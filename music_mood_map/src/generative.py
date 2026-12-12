"""Stage 2: a VAE and a conditional WGAN-GP for the 8 audio features,
plus the metrics we use to check them."""
import numpy as np
import torch
from scipy import linalg
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from torch import nn


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- VAE
class VAE(nn.Module):
    def __init__(self, d_in=8, d_hidden=32, d_latent=2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(),
                                 nn.Linear(d_hidden, d_hidden), nn.ReLU())
        self.mu = nn.Linear(d_hidden, d_latent)
        self.logvar = nn.Linear(d_hidden, d_latent)
        self.dec = nn.Sequential(nn.Linear(d_latent, d_hidden), nn.ReLU(),
                                 nn.Linear(d_hidden, d_hidden), nn.ReLU(),
                                 nn.Linear(d_hidden, d_in))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.dec(z), mu, logvar


def train_vae(X, beta=1.0, d_latent=2, epochs=60, seed=0, lr=2e-3, batch=128):
    """X is a numpy array (already scaled). Returns model and last-epoch losses."""
    seed_all(seed)
    data = torch.tensor(X, dtype=torch.float32)
    model = VAE(X.shape[1], 32, d_latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(data))
        rec_sum, kl_sum = 0.0, 0.0
        for i in range(0, len(data), batch):
            xb = data[perm[i:i + batch]]
            recon, mu, logvar = model(xb)
            rec = ((recon - xb) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            rec_sum += rec.item() * len(xb)
            kl_sum += kl.item() * len(xb)
    return model, {"recon": rec_sum / len(data), "kl": kl_sum / len(data)}


@torch.no_grad()
def vae_latent(model, X):
    mu, _ = model.encode(torch.tensor(X, dtype=torch.float32))
    return mu.numpy().astype(np.float64)


@torch.no_grad()
def vae_sample(model, n, d_latent=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, d_latent, generator=g)
    return model.dec(z).numpy().astype(np.float64)


@torch.no_grad()
def vae_interpolate(model, x_a, x_b, steps=8):
    """Walk in latent space from track A to track B and decode every step."""
    mu, _ = model.encode(torch.tensor(np.vstack([x_a, x_b]), dtype=torch.float32))
    w = torch.linspace(0, 1, steps).unsqueeze(1)
    z = (1 - w) * mu[0] + w * mu[1]
    return model.dec(z).numpy().astype(np.float64)


# ---------------------------------------------------------------- GAN
class Gen(nn.Module):
    def __init__(self, d_noise, n_cls, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_noise + n_cls, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, d_out))

    def forward(self, z, y):
        return self.net(torch.cat([z, y], 1))


class Critic(nn.Module):
    def __init__(self, d_in, n_cls):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in + n_cls, 64), nn.LeakyReLU(0.2),
                                 nn.Linear(64, 64), nn.LeakyReLU(0.2),
                                 nn.Linear(64, 1))

    def forward(self, x, y):
        return self.net(torch.cat([x, y], 1))


def _grad_penalty(critic, real, fake, y):
    eps = torch.rand(real.size(0), 1)
    mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
    score = critic(mix, y)
    grad = torch.autograd.grad(score.sum(), mix, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


def train_cwgan(X, y, n_cls, steps=2000, seed=0, d_noise=16, batch=128,
                n_critic=5, gp_weight=10.0):
    """Conditional WGAN-GP. y is an integer genre id for each row."""
    seed_all(seed)
    data = torch.tensor(X, dtype=torch.float32)
    onehot = torch.eye(n_cls)[torch.tensor(y)]
    G = Gen(d_noise, n_cls, X.shape[1])
    C = Critic(X.shape[1], n_cls)
    optG = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    optC = torch.optim.Adam(C.parameters(), lr=1e-4, betas=(0.5, 0.9))
    for _ in range(steps):
        for _ in range(n_critic):
            idx = torch.randint(0, len(data), (batch,))
            real, lab = data[idx], onehot[idx]
            fake = G(torch.randn(batch, d_noise), lab).detach()
            loss_c = C(fake, lab).mean() - C(real, lab).mean() \
                + gp_weight * _grad_penalty(C, real, fake, lab)
            optC.zero_grad()
            loss_c.backward()
            optC.step()
        idx = torch.randint(0, len(data), (batch,))
        lab = onehot[idx]
        loss_g = -C(G(torch.randn(batch, d_noise), lab), lab).mean()
        optG.zero_grad()
        loss_g.backward()
        optG.step()
    return G


@torch.no_grad()
def gan_sample(G, y, n_cls, d_noise=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    lab = torch.eye(n_cls)[torch.tensor(y)]
    return G(torch.randn(len(y), d_noise, generator=g), lab).numpy().astype(np.float64)


# ------------------------------------------------------------ metrics
def frechet_distance(a, b):
    """Same formula as FID, but on the raw 8-d feature vectors."""
    mu_a, mu_b = a.mean(0), b.mean(0)
    cov_a, cov_b = np.cov(a.T), np.cov(b.T)
    covmean = linalg.sqrtm(cov_a @ cov_b)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_a - mu_b
    return float(diff @ diff + np.trace(cov_a + cov_b - 2 * covmean))


def mode_collapse_test(real, fake, k=8, seed=0):
    """Concrete mode-collapse check.
    1. cut the REAL data into k regions with KMeans
    2. see how many of the regions the fake samples actually land in
    3. compare the share of fake points per region with the real share.
    A collapsed generator leaves regions empty and piles up in a few."""
    km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(real)
    p = np.bincount(km.labels_, minlength=k) / len(real)
    q = np.bincount(km.predict(fake), minlength=k) / len(fake)
    covered = int((q >= 0.2 * p).sum())          # region has at least 20% of its fair share
    tv = 0.5 * np.abs(p - q).sum()               # total variation distance, 0 = same
    # spread of the fake data compared to real (1 = same spread)
    rng = np.random.default_rng(seed)
    ia = rng.choice(len(real), min(1000, len(real)), replace=False)
    ib = rng.choice(len(fake), min(1000, len(fake)), replace=False)
    d_real = np.linalg.norm(real[ia][:, None] - real[ia][None], axis=2).mean()
    d_fake = np.linalg.norm(fake[ib][:, None] - fake[ib][None], axis=2).mean()
    return {"regions_covered": covered, "regions_total": k,
            "tv_distance": float(tv), "spread_ratio": float(d_fake / d_real)}


def nn_privacy(fake, train, test, near_quantile=0.05):
    """Distance from each fake point to the closest real TRAIN point, and
    to the closest real TEST point (never seen by the generator).
    If fake points are much closer to train than to test, the model memorised.
    Also: how many fake points are 'almost copies' of a train track."""
    nn_train = NearestNeighbors(n_neighbors=1).fit(train)
    d_train = nn_train.kneighbors(fake)[0][:, 0]
    d_test = NearestNeighbors(n_neighbors=1).fit(test).kneighbors(fake)[0][:, 0]
    # baseline: how close real train points are to each other
    d_base = NearestNeighbors(n_neighbors=2).fit(train).kneighbors(train)[0][:, 1]
    thr = np.quantile(d_base, near_quantile)
    return {"median_d_train": float(np.median(d_train)),
            "median_d_test": float(np.median(d_test)),
            "ratio_train_over_test": float(np.median(d_train) / np.median(d_test)),
            "share_near_copies": float((d_train < thr).mean()),
            "baseline_share": near_quantile}, d_train, nn_train
