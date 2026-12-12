from fastapi.testclient import TestClient

GOOD = {"acousticness": 0.4, "danceability": 0.6, "energy": 0.7,
        "instrumentalness": 0.1, "liveness": 0.15, "speechiness": 0.05,
        "tempo": 125, "valence": 0.5}


def make_client(bundle_path, monkeypatch):
    import app.main as m
    monkeypatch.setattr(m, "MODEL_PATH", bundle_path)
    m.state["bundle"] = None
    return TestClient(m.app)


def test_health(bundle_path, monkeypatch):
    r = make_client(bundle_path, monkeypatch).get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_predict_ok(bundle_path, monkeypatch):
    r = make_client(bundle_path, monkeypatch).post("/predict", json={**GOOD, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert len(body["similar_tracks"]) == 3
    assert 0 <= body["mood_cluster"] < 4


def test_predict_rejects_out_of_range(bundle_path, monkeypatch):
    bad = {**GOOD, "energy": 1.7}
    assert make_client(bundle_path, monkeypatch).post("/predict", json=bad).status_code == 422


def test_predict_rejects_missing_field(bundle_path, monkeypatch):
    bad = {k: v for k, v in GOOD.items() if k != "valence"}
    assert make_client(bundle_path, monkeypatch).post("/predict", json=bad).status_code == 422


def test_predict_without_model(monkeypatch, tmp_path):
    c = make_client(str(tmp_path / "nope.joblib"), monkeypatch)
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/predict", json=GOOD).status_code == 503
