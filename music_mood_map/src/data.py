"""Loading and cleaning the Free Music Archive (FMA) metadata.

We use two files from fma_metadata.zip:
  tracks.csv   - title, artist, genre, listens, artist location, language
  echonest.csv - audio features (valence, energy, ...) for ~13k tracks
"""
import numpy as np
import pandas as pd

# the 8 audio features we use as "sound"
FEATURES = ["acousticness", "danceability", "energy", "instrumentalness",
            "liveness", "speechiness", "tempo", "valence"]

# these are very skewed (lots of values near 0), so we log them first
SKEWED = ["instrumentalness", "liveness", "speechiness"]


def load_fma(folder):
    """Read tracks.csv and echonest.csv and join them into one flat table."""
    tracks = pd.read_csv(f"{folder}/tracks.csv", index_col=0, header=[0, 1])
    echo = pd.read_csv(f"{folder}/echonest.csv", index_col=0, header=[0, 1, 2])

    audio = echo["echonest"]["audio_features"][FEATURES].copy()

    df = pd.DataFrame(index=audio.index)
    for col in FEATURES:
        df[col] = audio[col]

    t = tracks.reindex(audio.index)
    df["title"] = t[("track", "title")]
    df["artist"] = t[("artist", "name")]
    df["genre"] = t[("track", "genre_top")]
    df["listens"] = t[("track", "listens")]
    df["language"] = t[("track", "language_code")]
    df["lat"] = t[("artist", "latitude")]
    df["lon"] = t[("artist", "longitude")]
    df.index.name = "track_id"
    return df


def add_region(df):
    """Very rough region from artist coordinates (boxes, not exact borders)."""
    lat, lon = df["lat"], df["lon"]
    region = pd.Series("Unknown", index=df.index)
    known = lat.notna() & lon.notna()
    na = known & (lon < -30) & (lat > 7)
    sa = known & (lon < -30) & (lat <= 7)
    eu = known & (lon >= -30) & (lon <= 45) & (lat >= 35)
    other = known & ~(na | sa | eu)
    region[na] = "North America"
    region[sa] = "South America"
    region[eu] = "Europe"
    region[other] = "Rest of world"
    df = df.copy()
    df["region"] = region
    return df


def clean(df):
    """Drop rows with missing audio features or listens, add popularity."""
    df = df.dropna(subset=FEATURES + ["listens"]).copy()
    df = df[df["tempo"] > 0]
    df["log_listens"] = np.log1p(df["listens"])
    # popularity tier by listens: bottom 50%, middle 30%, top 20%
    q50, q80 = df["listens"].quantile([0.5, 0.8])
    df["pop_tier"] = np.where(df["listens"] >= q80, "head",
                      np.where(df["listens"] >= q50, "middle", "tail"))
    df["is_hit"] = (df["listens"] >= df["listens"].quantile(0.75)).astype(int)
    return df.reset_index()


def make_fake_fma(n=3000, seed=0):
    """Small fake dataset with the same columns. Used in tests and CI only,
    so the pipeline can run without downloading 340 MB."""
    rng = np.random.default_rng(seed)
    genres = ["Rock", "Electronic", "Hip-Hop", "Folk", "Experimental"]
    g = rng.choice(genres, n)
    shift = {"Rock": 0.0, "Electronic": 0.15, "Hip-Hop": 0.1,
             "Folk": -0.15, "Experimental": -0.05}
    base = np.array([shift[x] for x in g])
    df = pd.DataFrame({
        "acousticness": np.clip(0.5 - base + rng.normal(0, .25, n), 0, 1),
        "danceability": np.clip(0.5 + base + rng.normal(0, .15, n), 0, 1),
        "energy": np.clip(0.55 + base + rng.normal(0, .2, n), 0, 1),
        "instrumentalness": np.clip(rng.beta(0.4, 1.2, n), 0, 1),
        "liveness": np.clip(rng.beta(1.2, 6, n), 0, 1),
        "speechiness": np.clip(rng.beta(1, 10, n), 0, 1),
        "tempo": np.clip(rng.normal(120 + 20 * base, 25, n), 50, 220),
        "valence": np.clip(0.45 + base + rng.normal(0, .22, n), 0, 1),
    })
    df["title"] = [f"track {i}" for i in range(n)]
    df["artist"] = [f"artist {i % 400}" for i in range(n)]
    df["genre"] = g
    df["listens"] = rng.lognormal(7, 1.3, n).astype(int)
    df["language"] = rng.choice(["en", "es", np.nan], n, p=[.2, .05, .75])
    df["lat"] = rng.choice([40.0, 50.0, -20.0, 35.0, np.nan], n)
    df["lon"] = rng.choice([-74.0, 10.0, -60.0, 120.0, np.nan], n)
    df.index.name = "track_id"
    return df
