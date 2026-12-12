# The Music Mood Map: taste and bias

Final project for Machine Learning II (RK2), variant 9.
Thesis: **clusters follow popularity, not sound.**

I cluster tracks from the Free Music Archive (about 13k tracks, Echo Nest audio features) using sound only, then check whether the clusters and a "find similar tracks" recommender still follow popularity, region or language.

## What was done

**Stage 1. Unsupervised learning**
- EDA, log-scaling of skewed features, standardisation
- PCA and t-SNE, with trustworthiness scores to check how far the 2D pictures can be trusted
- KMeans and Gaussian Mixture; number of clusters chosen by 4 criteria (silhouette, Davies-Bouldin, Calinski-Harabasz, GMM BIC)
- Stability: Adjusted Rand Index over 20 bootstrap samples
- Plain-language profile of every cluster, comparison with official genres
- Null-model experiment (shuffled columns, single Gaussian blob) showing when good-looking clusters mean nothing

**Stage 2. Generative models**
- VAE (beta sweep, latent space plot, interpolation between two tracks)
- Conditional WGAN-GP
- Mode-collapse test, Fréchet distance, train-on-synthetic-test-on-real, nearest-neighbour privacy check, nearest real tracks for generated ones
- 5 seeds, results as mean ± std

**Stage 3. Ethics and bias**
- Do clusters follow popularity, region or language? (Kruskal-Wallis with effect size, Cramér's V, R² of sound to popularity)
- Popularity bias of the recommender: lift, exposure Gini, exposure ratio by group
- Fairness of a "hit" model across regions: demographic parity and equalized odds with 95% bootstrap intervals
- Intersectional subgroup (region x genre), proxy feature analysis
- Mitigation with per-group thresholds and an accuracy-vs-fairness trade-off curve
- One-page Model Card

**Stage 4. MLOps**
- FastAPI service with `/health` and `/predict` (Pydantic validation), Dockerfile
- 20 pytest tests, GitHub Actions (lint, tests, docker build and smoke test)
- MLflow run tracking
- Drift simulation with PSI and KS test; rollback plan in this README

**Stage 5. Case study and future trends**
- Netflix Prize and re-identification of "anonymous" ratings, tied to a small re-identification experiment on audio features
- Essay "My project in 2030"

## Repository

| Path | Content |
|---|---|
| `notebooks/music_mood_map.ipynb` | main notebook, runs all stages in Colab |
| `src/` | data, clustering, VAE/GAN, fairness, drift, model bundle |
| `app/main.py` | FastAPI service |
| `tests/` | pytest tests |
| `scripts/make_report.py` | builds the PDF report and Model Card from `results/results.json` |
| `Dockerfile`, `.github/workflows/ci.yml` | container and CI |

## Reproducibility
Fixed seed (42), results that depend on randomness are repeated with 5 seeds. Every number in the report is generated from `results/results.json`.

## Limits
Region and language are mostly missing and not missing at random. FMA is a free-music catalogue, not mainstream pop. Listens are counts from one website.
