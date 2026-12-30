# Synthetic benchmark (measured locally)

**Demonstration only.** This dataset contains 36 fictional films, 120 simulated users and 2,640 interactions. It is not an estimate of performance on real movie ratings.

Training: 1,847 interactions; validation: 397; test: 396. Eligible validation users: 56; eligible test users: 51. 300 bootstrap resamples.

| Method | NDCG@10 | 95% bootstrap interval | Recall@10 | Catalog coverage@10 |
|---|---:|---:|---:|---:|
| popular | 0.186 | [0.110, 0.265] | 0.359 | 0.667 |
| content | 0.538 | [0.417, 0.641] | 0.696 | 1.000 |
| latent | 0.186 | [0.115, 0.265] | 0.340 | 0.778 |
| knn | 0.512 | [0.409, 0.632] | 0.716 | 1.000 |
| hybrid | 0.538 | [0.429, 0.639] | 0.696 | 1.000 |

Validation selected alpha = 0.00. The hybrid therefore collapses to content ranking on this fixture; it is not a distinct improvement. The independently sampled bootstrap intervals may differ slightly despite identical measured rankings. The genre-driven simulator favors content. No claim is made about actual MovieLens/TMDB performance.

Reproduce: `python -m src.train --demo --bootstrap 300`. The exact timestamp ranges, alpha grid scores and full metrics are emitted under `artifacts/demo/`.
