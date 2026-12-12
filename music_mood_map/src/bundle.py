"""Everything the API needs, packed in one file (joblib)."""
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from src.clustering import describe_clusters
from src.data import FEATURES
from src.prep import Prep


def build_bundle(df, k, seed=0):
    prep = Prep()
    Z = prep.fit_transform(df[FEATURES].values)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
    _, names = describe_clusters(df, km.labels_, FEATURES)
    index = NearestNeighbors(n_neighbors=21).fit(Z)
    catalog = df[["track_id", "title", "artist", "genre"]].reset_index(drop=True)
    return {"prep": prep, "kmeans": km, "mood_names": names, "index": index,
            "catalog": catalog, "features": FEATURES,
            "train_means": df[FEATURES].mean().to_dict()}


def save_bundle(bundle, path):
    joblib.dump(bundle, path)


def load_bundle(path):
    return joblib.load(path)


def predict_one(bundle, values, k_similar=5):
    """values: dict feature -> number. Returns mood and similar tracks."""
    x = np.array([[values[f] for f in bundle["features"]]], dtype=float)
    z = bundle["prep"].transform(x)
    cid = int(bundle["kmeans"].predict(z)[0])
    dist, idx = bundle["index"].kneighbors(z, n_neighbors=k_similar)
    cat = bundle["catalog"]
    similar = []
    for d, i in zip(dist[0], idx[0]):
        row = cat.iloc[int(i)]
        similar.append({"track_id": int(row["track_id"]), "title": str(row["title"]),
                        "artist": str(row["artist"]), "genre": str(row["genre"]),
                        "distance": round(float(d), 4)})
    return {"mood_cluster": cid, "mood_name": bundle["mood_names"][cid],
            "similar_tracks": similar}
