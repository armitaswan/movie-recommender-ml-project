# CineScope: a leakage-aware movie recommendation benchmark

**Armita Mehri Some'e · Computer Science, Shahid Beheshti University**

[Interactive project demo](https://cinescope-recommendation-lab.mahditk.chatgpt.site) · [Full benchmark](movielens-results.md) · [Methodology](methodology.md)

## Research question

How do content, collaborative, latent and hybrid ranking methods compare when recommending future positively rated films under a strict chronological holdout, and how sensitive are the findings to cold-start users and the choice of cutoff?

## Experimental design

- Dataset: MovieLens 100K, a fixed benchmark of 100,000 explicit ratings from 943 users across 1,682 films (1997–1998).
- No user demographic data used; content features are titles and genres. The original coursework supported richer metadata, which is not available in this benchmark.
- Global chronological split: 69,997 training ratings, 15,003 validation ratings and 15,000 test ratings. All fitting uses training data only.
- Five ranking approaches: shrinkage popularity, TF-IDF/cosine content, sparse truncated SVD residuals, item cosine neighborhood and percentile-rank fusion.
- Hybrid collaborative weight selected from 0, .25, .5, .75, 1 by validation NDCG@20; selected alpha .75. No test-based tuning.
- Relevant items: previously unseen films rated at least 4/5. Full metadata catalog is used for ranking, not sampled negatives.
- Report macro-averaged precision, recall, hit rate, MAP, NDCG, novelty, diversity and global coverage at K=5, 10 and 20; 1,000 percentile bootstrap resamples over users for primary uncertainty intervals.

## Findings

| Method | Overall NDCG@10 (n=212) | Warm NDCG@10 (n=57) | Overall recall@10 |
|---|---:|---:|---:|
| Popularity | 0.1858 | 0.1165 | **0.0719** |
| Content | 0.1662 | 0.0438 | 0.0545 |
| Latent factors | 0.1821 | 0.1028 | 0.0631 |
| Item-KNN | **0.1943** | **0.1482** | 0.0638 |
| Hybrid | 0.1907 | 0.1349 | 0.0654 |

155 of 212 eligible test users lack training history. All five methods fall back to the same popularity ranking for them (NDCG@10 = .2112). The warm cohort provides a clearer view of personalization.

## Exploratory robustness

We refit each model and retune alpha independently at three global chronological split ratios. The test cohorts change with cutoffs; these are sensitivity experiments, not independent replications. All alpha selections equal .75.

| Train/validation/test | Eligible / warm | Item-KNN overall | Hybrid overall | Item-KNN warm | Hybrid warm |
|---|---:|---:|---:|---:|---:|
| 60/20/20 | 290 / 77 | 0.1857 | 0.1778 | 0.1407 | 0.1110 |
| 70/15/15 | 212 / 57 | 0.1943 | 0.1907 | 0.1482 | 0.1349 |
| 80/10/10 | 153 / 57 | 0.1856 | 0.1759 | 0.1375 | 0.1113 |

Item-KNN leads NDCG@10 descriptively in all three protocols. For the main 70/15/15 split, paired bootstrap differences using the same users (2,000 resamples) were:

| Comparison | Overall delta | 95% paired interval | Warm delta | 95% paired interval |
|---|---:|---:|---:|---:|
| KNN − popularity | +0.0085 | [−0.0090, +0.0267] | +0.0317 | [−0.0317, +0.0959] |
| Hybrid − popularity | +0.0049 | [−0.0118, +0.0220] | +0.0183 | [−0.0432, +0.0787] |
| Hybrid − KNN | −0.0036 | [−0.0144, +0.0069] | −0.0134 | [−0.0519, +0.0259] |

All non-degenerate intervals include zero. The experiment does not establish a reliable performance advantage. These exploratory comparisons have no multiplicity correction; no hypothesis-test or causal claim is made.

## Architecture

```
  Official archive → checksum + normalization → timestamp split
                                                     │
                         training ────────→ 5 ranking methods → frozen models
                         validation ──────→ alpha selection ───┘
                         held-out test ───→ evaluation only ──→ aggregate CSV
                                                               │
           Python / FastAPI ← model artifacts (local only)     └→ public report
           Browser demo ← synthetic model export + aggregate research results
```

The public browser demo is computed from the separately generated fictional dataset, not the licensed raw ratings or their fitted user-level artifacts.

## Limitations and next steps

- The benchmark dates from 1997–1998; conclusions cannot generalize to modern platforms.
- A fixed full metadata catalog implicitly assumes item availability at the cutoff. A production study would use time-stamped catalog availability.
- The severe cold-start imbalance makes overall metrics insufficient for ranking personalized methods; report matched warm and cold cohorts.
- Unrated items are unknown relevance, not true negatives. Bibliographic data is limited to titles and genres in this benchmark.
- Sensitivity protocols overlap, so their results are not independent. Bootstrap intervals are user-level descriptive uncertainty estimates, not corrected significance tests.
- Next research directions: temporal item availability, additional metadata and datasets, tuned explicit-feedback matrix factorization, popularity bias, calibration and user-facing evaluation.

## Reproduce

```bash
pip install -r requirements.txt
python -m src.train --movielens --k 5 10 20 --bootstrap 1000
python -m src.research --bootstrap 2000
python -m unittest discover -s tests -v
```

The official archive is downloaded and verified using a pinned SHA-256. The outputs in `docs/results/` are aggregated; source ratings and user-level records are not shared. The [robustness record](results/robustness.json) records exact package versions, cutoff dates, counts, grid scores and seed. See [paired results](results/paired.csv) and [split sensitivity](results/sensitivity.csv).

**Dataset citation:** F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), Article 19. DOI: [10.1145/2827872](https://doi.org/10.1145/2827872). [Source and usage conditions](https://grouplens.org/datasets/movielens/100k/). No endorsement by GroupLens or the University of Minnesota is implied.
