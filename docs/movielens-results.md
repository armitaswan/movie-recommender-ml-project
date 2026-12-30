# MovieLens 100K benchmark — measured results

**Dataset:** GroupLens MovieLens 100K, collected in 1997–1998. 100,000 ratings, 943 users, 1,682 movies. Official archive SHA-256: `50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`. No raw data, user IDs, demographic information, or fitted artifacts are redistributed. The dataset is used only for noncommercial research evaluation. See [official source and license](https://grouplens.org/datasets/movielens/100k/).

## Protocol

Global chronological split: 69,997 train; 15,003 validation; 15,000 test interactions. 239 eligible validation users; 212 eligible test users (57 warm, 155 cold). Relevant targets are unseen films rated ≥4. Alpha selected using **validation NDCG@20**: 0.75. No test-set tuning. Fixed catalog; title and genre metadata only (no plot, cast, crew or tags). 1,000 user bootstrap resamples.

## Test ranking at K=10

| Method | NDCG | 95% CI | Recall | Coverage |
|---|---:|---:|---:|---:|
| popular | 0.1858 | [0.1581, 0.2134] | 0.0719 | 0.0238 |
| content | 0.1662 | [0.1392, 0.1931] | 0.0545 | 0.0951 |
| latent | 0.1821 | [0.1538, 0.2092] | 0.0631 | 0.0636 |
| knn | 0.1943 | [0.1668, 0.2259] | 0.0638 | 0.0702 |
| hybrid | 0.1907 | [0.1622, 0.2211] | 0.0654 | 0.0743 |

## Warm versus cold users (NDCG@10)

| Method | Warm (57) | Cold (155) |
|---|---:|---:|
| popular | 0.1165 | 0.2112 |
| content | 0.0438 | 0.2112 |
| latent | 0.1028 | 0.2112 |
| knn | 0.1482 | 0.2112 |
| hybrid | 0.1349 | 0.2112 |

Item-KNN had the highest NDCG@10 (0.1943 overall, 0.1482 warm). Hybrid is close (0.1907 overall, 0.1349 warm), with no significance claim. Popularity had the best overall recall@10 (0.0719). Content achieved the most catalog coverage (9.51%). Most eligible users are new to training; all methods correctly fall back to the same popularity ranking for users without a profile. Report the warm results separately so cold-start effects do not obscure personalization. Historical dataset, limited title/genre metadata, single split, and fixed catalog assumptions limit modern generalization.

## Reproduce

```bash
python -m src.train --movielens --k 5 10 20 --bootstrap 1000
```

Full aggregate results: [metrics.csv](results/metrics.csv), [segments.csv](results/segments.csv), [run.json](results/run.json).

## Citation

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [DOI: 10.1145/2827872](https://doi.org/10.1145/2827872). This project is independent and is not endorsed by the University of Minnesota or GroupLens.
