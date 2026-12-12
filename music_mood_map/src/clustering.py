"""Stage 1 helpers: choosing k, stability, profiles, null model."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture


def score_k(X, ks, seed=0, sil_sample=4000):
    """Try several k and collect all the criteria in one table."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        gm = GaussianMixture(n_components=k, random_state=seed, n_init=2).fit(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_, sample_size=min(sil_sample, len(X)), random_state=seed),
            "davies_bouldin": davies_bouldin_score(X, km.labels_),
            "calinski_harabasz": calinski_harabasz_score(X, km.labels_),
            "gmm_bic": gm.bic(X),
        })
    return pd.DataFrame(rows)


def pick_k(table):
    """Each criterion votes for its best k. Majority wins, ties go to smaller k."""
    votes = {
        "silhouette": table.loc[table["silhouette"].idxmax(), "k"],
        "davies_bouldin": table.loc[table["davies_bouldin"].idxmin(), "k"],
        "calinski_harabasz": table.loc[table["calinski_harabasz"].idxmax(), "k"],
        "gmm_bic": table.loc[table["gmm_bic"].idxmin(), "k"],
    }
    counts = pd.Series(list(votes.values())).value_counts()
    best = counts[counts == counts.max()].index.min()
    return int(best), {k: int(v) for k, v in votes.items()}


def bootstrap_ari(X, k, n_boot=20, seed=0):
    """Fit KMeans on a bootstrap sample, label ALL points, compare to the
    labels from the full data with Adjusted Rand Index."""
    ref = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        km = KMeans(n_clusters=k, n_init=5, random_state=b).fit(X[idx])
        out.append(adjusted_rand_score(ref, km.predict(X)))
    return np.array(out)


def describe_clusters(df_raw, labels, features, top=2):
    """Plain-language profile: which features are clearly above/below average."""
    z = (df_raw[features] - df_raw[features].mean()) / df_raw[features].std()
    z["cluster"] = labels
    means = z.groupby("cluster").mean()
    words = {
        "acousticness": ("electric", "acoustic"),
        "danceability": ("hard to dance to", "danceable"),
        "energy": ("calm", "energetic"),
        "instrumentalness": ("vocal", "instrumental"),
        "liveness": ("studio", "live-sounding"),
        "speechiness": ("sung", "speech-heavy"),
        "tempo": ("slow", "fast"),
        "valence": ("dark / sad", "happy / bright"),
    }
    names = {}
    for c, row in means.iterrows():
        strong = row.abs().sort_values(ascending=False).head(top).index
        parts = [words[f][1] if row[f] > 0 else words[f][0] for f in strong]
        names[c] = ", ".join(parts)
    return means, names


def null_model_scores(X, ks, kind="shuffle", seed=0):
    """Silhouette on data that has NO cluster structure by construction.
    shuffle  - each column shuffled on its own (keeps every histogram,
               kills all relations between features)
    gaussian - one big blob with the same mean and covariance"""
    rng = np.random.default_rng(seed)
    if kind == "shuffle":
        Xn = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    else:
        Xn = rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X))
    out = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Xn)
        out.append(silhouette_score(Xn, km.labels_, sample_size=min(4000, len(Xn)), random_state=seed))
    return np.array(out)
