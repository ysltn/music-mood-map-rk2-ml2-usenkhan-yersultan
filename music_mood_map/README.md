# The Music Mood Map

ML II, RK2 final project, variant 9. Author: Ussenkhan Yersultan Altayuly.

**Thesis:** clusters follow popularity, not sound.
I cluster tracks by their audio features only, then check whether the clusters and a "find similar tracks" recommender still follow popularity, region or language.

Data: Free Music Archive (FMA) metadata, Echo Nest audio features, about 13k tracks.
Source: https://github.com/mdeff/fma (the notebook downloads `fma_metadata.zip`, about 340 MB).

## What is in the repo

```
notebooks/music_mood_map.ipynb   main notebook, Stages 1-5, writes results/results.json and the figures
src/                             data loading, clustering, VAE/GAN, fairness, drift, model bundle
app/main.py                      FastAPI service (/health, /predict)
tests/                           pytest tests (API, drift, fairness, clustering, VAE/GAN)
scripts/make_report.py           builds report.pdf and model_card.pdf from results/results.json
.github/workflows/ci.yml         lint, tests, docker build
Dockerfile, requirements*.txt
```

## Run it

**Colab (what I use).** Upload the project zip, then:
```
!unzip -q music_mood_map.zip
%cd music_mood_map
```
Open `notebooks/music_mood_map.ipynb` and run all cells (about 15-25 minutes on CPU, the GAN loop is the slow part).
Then run `!python scripts/make_report.py` to get `report.pdf` and `model_card.pdf`.

**Locally.**
```
pip install -r requirements.txt
jupyter notebook notebooks/music_mood_map.ipynb
```

Every random step uses `SEED = 42`. Things that depend on randomness (VAE, GAN, TSTR) are run with 5 seeds and shown as mean ± std. The null model, bootstrap and attack experiments use fixed seeds too.
Setting `USE_FAKE = True` in the first cell runs the whole notebook on a small fake dataset in a few minutes. I use it only to check that the code runs.

## API

```
uvicorn app.main:app --reload
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"acousticness":0.2,"danceability":0.7,"energy":0.8,"instrumentalness":0.05,"liveness":0.1,"speechiness":0.05,"tempo":128,"valence":0.7,"k":3}'
```
`/predict` returns the mood cluster and the k most similar tracks. Input ranges are checked by Pydantic (422 on bad input). If the model file is missing it returns 503.
The model file `models/bundle.joblib` is created by the notebook (Stage 4).

## Docker

```
docker build -t music-mood-map .
docker run -p 8000:8000 music-mood-map
```

## Tests and CI

```
ruff check .
pytest -q
```
CI runs lint, tests and a docker build with a small fake model plus a `/health` smoke test.
What it does **not** check: model quality on the real FMA data (the data is not in the repo), fairness on real data, load on the service.

## MLflow

The notebook logs one run (parameters, main metrics, model bundle, model card) to `./mlruns`. Open it with `mlflow ui`.

## Monitoring and rollback plan

Monitoring: every batch of new tracks is compared with the training data per feature using PSI (alert at 0.25) and the KS test (p < 0.01). Also watch the share of tracks per mood cluster and the distance to the nearest catalogue track.

When an alert fires:
1. Check the input pipeline first (units, missing values, new feature extractor). That is a bug, not drift.
2. If the data is fine, it is data drift. Check if the mood clusters still describe the new tracks. If not, retrain.
3. Concept drift (meaning of "mood" or "hit" changes) needs feedback labels. Without them, watch quality indirectly.

Rollback:
1. Every model is saved as `models/bundle.joblib` and tagged in git (e.g. `model-v1`).
2. To roll back: `git checkout model-v1 -- models/bundle.joblib`, rebuild the image (`docker build -t music-mood-map:v1 .`) and run it.
3. Or run the previous image tag: `docker run -p 8000:8000 music-mood-map:v1`.
4. Check `/health` and one `/predict` call, then check the cluster shares are back to the reference.

## Limits

Region and language are mostly missing and not missing at random. FMA is a free-music catalogue, not mainstream pop. Listens are the counts of one website. See the report for details.

## AI tools

I used an AI assistant (Claude) to help structure the code and draft the report text. I ran everything myself, and I can explain and reproduce every part.
