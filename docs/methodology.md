# Methodology and limitations

## Question

Can content, collaborative and hybrid ranking signals recommend future positively rated films that a user has not already interacted with?

## Protocol

The evaluation uses one globally ordered time split. Interactions strictly earlier than the first cutoff train all rating-dependent models. Interactions between cutoffs select a hybrid blending weight. Later interactions are used only for the final measurement. Repeated user/item pairs retain the first observation so later ratings cannot change historical inputs. Metadata is treated as a fixed catalog known at training time; if using time-stamped real metadata, constrain that catalog to availability at the cutoff to eliminate future-catalog exposure.

User targets are all previously unseen held-out films rated at least 4. Users without such a target are excluded and their count is not silently represented as test accuracy. Users without training data are included when they have relevant held-out items, using fallback popularity. Report warm/cold segments separately.

All methods rank against the same underlying metadata catalog. Collaborative-only methods can rank items supported by training interactions; unsupported candidates have no collaborative score. This is a deliberate distinction rather than treating unknown collaborative scores as confident estimates. If a method has no usable scores, it falls back to popularity. Training histories and favorites are excluded. Validation is never merged back into the model: test metrics measure a frozen training-only model.

## Models

- Popularity uses a global rating mean plus item count shrinkage (10 pseudo-observations).
- Content uses normalized TF-IDF vectors and positive user-history weights above 3 stars. The cosine profile is sparse; no dense movie-by-vocabulary matrix is stored.
- Latent factors use truncated SVD of a sparse item-mean-centered rating residual matrix. Missing entries are represented as zero after centering. This is a simple reproducible latent baseline rather than an optimized explicit-feedback matrix-factorization objective.
- Neighborhood similarity uses normalized per-item positive ratings in user space and a weighted average of positive seed affinities, avoiding a full dense item-item matrix in the Python engine.
- Hybrid blends percentile ranks of the available signals. Ties are deterministic (movie ID). The alpha grid is 0, 0.25, 0.5, 0.75, 1; selection uses mean validation NDCG at the largest configured K. Missing signal families are omitted, not invented.

## Metrics

Precision and recall are binary-relevance top-K metrics with fixed K denominator for precision. MAP and NDCG handle multiple relevant items. Hit rate indicates whether any target is retrieved. Novelty is self-information using smoothed training audience frequency. Diversity is mean pairwise cosine distance in content space. Coverage is the unique recommended share of the full catalog, aggregated across users. Uncertainty estimates are percentile bootstrap intervals over users; they do not imply statistical significance between methods. Global coverage is descriptive and has no interval.

## Scientific limitations and next experiments

- The synthetic data intentionally contains genre preference structure. This favors content-based methods and cannot validate performance on authentic users.
- The synthetic split includes no entirely cold users. MovieLens 100K has 155 cold and 57 warm eligible test users; the separate segment results quantify the fallback and personalization tradeoff.
- A single global split is not enough to establish robust performance across periods. Evaluate rolling-origin cutoffs and multiple datasets. The real benchmark uses only MovieLens title/genre features rather than full plot or cast metadata.
- Explicit future likes do not fully represent satisfaction; unrated films are unknown, not necessarily negatives.
- No test-set tuning, claims of causal explanation, fabricated scores, or production-quality generalization claims.
- Full-catalog ranking is exact but the per-user cost can be substantial on large datasets. Start with a small matched catalog; consider approximate nearest neighbor retrieval and batched evaluation after establishing the exact baseline.
- Additional experiments: ablation of text features, tuned collaborative factor dimensions, alternative matrix-factorization objectives, cold-item analysis, diversity/accuracy tradeoff and group-level paired intervals.
