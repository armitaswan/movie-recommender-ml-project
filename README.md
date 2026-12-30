# CineScope — Movie Recommendation Lab

A reproducible recommendation-system portfolio project combining information retrieval, collaborative filtering, ranking evaluation and an interactive movie discovery interface.

Built from the original movie recommender course project. The original implementation is preserved in Git history, and the legacy model modules remain in the repository for reference. The current pipeline and demo use the unified engine in `src/engine.py`.

## Explore the demo

**[Live CineScope demo](https://cinescope-recommendation-lab.mahditk.chatgpt.site)** — interactive synthetic recommendations and the real MovieLens research dashboard, publicly accessible without a login.

- **[Standalone offline demo](demo/index.html):** download this single HTML file from GitHub (Raw → Save As) and open it in a browser. It runs entirely offline with a small fictional catalog and Python-generated model similarities.
- **Full Python application:** search the catalog, choose favorites, compare five recommendation approaches, change hybrid weighting and inspect relative signal strength on each recommendation.
- FastAPI exposes an interactive OpenAPI reference at `/docs`.

The demonstration dataset is deliberately synthetic (36 fictional movies and 2,640 generated interactions from 120 simulated users). No real rating data, private user information, API keys, posters or copyrighted media are bundled. Its metrics are a smoke test of the methodology, not evidence of real-world quality. The separate MovieLens 100K research benchmark uses 100,000 real ratings; see the [measured results](docs/movielens-results.md).

## Quick start

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/armitaswan/movie-recommender-ml-project.git
cd movie-recommender-ml-project
git checkout portfolio/recommender-pro
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train --demo
python -m app.app
```

Open **http://localhost:8000**.

The app can run without training first by building the demo model in memory; the benchmark charts appear after executing the experiment. For a single-file demo, optionally run `python -m src.export_demo`.

### Docker

```bash
docker build -t cinescope .
docker run --rm -p 8000:8000 cinescope
```

The container builds the synthetic benchmark and serves the complete application. It is suitable for deployment to a Docker-capable host; set the `PORT` environment variable if needed. The browser-only demo is hosted separately; the full Python API is still available for local or Docker deployment.

## Methods

| Method | Approach |
| --- | --- |
| Popularity | Training-only empirical-Bayes-style shrunken mean rating |
| Content | TF-IDF (unigrams/bigrams) over title, descriptions, genres, keywords and selected cast/crew; cosine matching to positively rated favorites |
| Latent | Sparse rating residuals and randomized truncated SVD; item bias plus reconstructed residual |
| Neighborhood | Weighted item-item cosine similarity in training-user space |
| Hybrid | Relative rank percentiles of content and available collaborative signals, with validation-selected weight |

These methods share a fixed catalog, exclude previously seen films, and handle missing taste signals with a popularity fallback. Signal bars are **relative score percentiles**, not probabilities or causal explanations. Explanations show actual overlapping metadata.

## Research brief

[Academic research brief](docs/research-brief.md) summarizes the question, architecture, measured findings, paired uncertainty and chronological sensitivity checks.

## Research protocol

1. Normalize IDs, timestamps, metadata and ratings, deduplicating user-item interactions.
2. Split interactions by global chronological cutoffs (approximately 70/15/15), keeping tied timestamps together.
3. Fit every rating-dependent method only on the training partition.
4. Tune hybrid weight on validation NDCG at the largest configured K, over a predefined five-point grid.
5. Evaluate the frozen model on held-out test interactions rated at least 4/5; rank against unseen catalog candidates.
6. Report Precision, Recall, Hit Rate, MAP, NDCG, Novelty, Intra-list Diversity and global Catalog Coverage at 5 and 10; calculate 95% bootstrap intervals over eligible users, seed 42.
7. Export per-user metrics, summary, segments and the exact data split to CSV/JSON.

See [methodology and limitations](docs/methodology.md), [synthetic benchmark](docs/demo-results.md), and [MovieLens 100K results](docs/movielens-results.md).

### Reproduce the real-data benchmark

```bash
python -m src.train --movielens --k 5 10 20 --bootstrap 1000
```

This downloads the fixed original MovieLens 100K archive directly from GroupLens and verifies its SHA-256. It uses title/genre metadata and ratings, not demographics. Raw data and fitted artifacts stay local, not on GitHub or the hosted demo. For personal research only, you can run the real-data model locally:

```bash
CINESCOPE_MODEL=artifacts/movielens100k/model.joblib python -m app.app
```

The original [GroupLens usage conditions](https://grouplens.org/datasets/movielens/100k/) apply: noncommercial research, attribution, no redistribution without permission. Cite Harper & Konstan (2015), DOI: 10.1145/2827872. No endorsement implied.

### Robustness and paired uncertainty

```bash
python -m src.research --bootstrap 2000
```

Refits and retunes the five methods on 60/20/20, 70/15/15 and 80/10/10 chronological partitions; reports NDCG@10 and recall by warm/cold cohort. Paired user-level bootstrap deltas with 2,000 resamples are reported for the main protocol, without a significance claim. See [research brief](docs/research-brief.md), [sensitivity](docs/results/sensitivity.csv), [paired intervals](docs/results/paired.csv), and [provenance](docs/results/robustness.json).

### Evaluate your own dataset

Bring authorized movie metadata and ratings CSVs in the original project format. Place these files in `data/`:

- `movies_metadata.csv`, `credits.csv`, `keywords.csv`
- `links.csv`, `ratings.csv` (or matching small variants)

```bash
python -m src.data_prep
python -m src.train --k 5 10 20 --bootstrap 1000
# macOS/Linux: use the newly trained model in the API
CINESCOPE_MODEL=artifacts/real/model.joblib python -m app.app
```

On Windows PowerShell, set `$env:CINESCOPE_MODEL="artifacts/real/model.joblib"` first. Load only model artifacts generated by yourself; joblib uses pickle. Do not expose an arbitrary private dataset as a public demo. Raw data and model artifacts are excluded from Git.

## Verification

```bash
pip install httpx
python -m unittest discover -s tests -v
python -m src.train --demo
python -m src.export_demo
python -m tests.check_offline     # requires Node.js
```

The CI workflow repeats tests and the synthetic experiment on Python 3.11/3.12. Offline ranking parity is tested against the Python model. The MovieLens benchmark is measured on the official 100K dataset and documented in docs/results. The original TMDB-based coursework dataset was not available; the real-data benchmark therefore uses only MovieLens title/genre metadata.

## Project map

```
src/datasets.py      normalization and deterministic synthetic fixture
src/engine.py        shared recommendation engine
src/experiment.py    temporal split, validation tuning, metrics and reports
src/data_prep.py      original CSV ingestion
src/train.py         end-to-end experiment CLI
src/eval.py          equivalent experiment entrypoint
src/export_demo.py   standalone demo generator
app/app.py           FastAPI service
app/static/          responsive UI and offline ranking implementation
demo/index.html      portable, single-file demo
tests/               engine, protocol, API and offline parity tests
docs/                methodology and measured synthetic results
```

Original project: Armita Mehri Some'e. This portfolio revision documents the methodology and preserves the original coursework history in the main branch.
