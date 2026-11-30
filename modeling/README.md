# CreatorLens modeling: video topics and performance

This folder turns one cohort of YouTube videos into two independent groupings per video:

1. **Topic cluster.** What the title is about, from sentence embeddings.
2. **Performance cluster.** How the video performed, from six engagement features. Fit separately for Shorts and long-form videos.

It then compares the two groupings and exports dashboard-ready CSVs, evaluation metrics, and review figures. The visualization team can build charts from the exports without retraining anything.

Everything is configured per cohort in `modeling/configs/*.json`. No paths, dates, cohort names, or cluster counts are hardcoded in the code.

---

## Quick start

From the repository root:

```bash
python -m pip install -r modeling/requirements.txt
python -m modeling.run --config modeling/configs/tech_kaggle_2025.json
```

Outputs are written to `data/processed/modeling/<run_name>/`. That folder is git-ignored, like all of `data/`. The first run downloads the `all-MiniLM-L6-v2` embedding model. Embeddings are cached in `data/interim/modeling/`.

Every run ends by validating its own exports; it fails loudly if they are incomplete. Other commands:

| Command | Needs | What it does |
|---|---|---|
| `python -m modeling.interactive <run_dir>` | pandas, plotly | Writes the interactive 3D HTML from `videos.csv`. The pipeline does this automatically when plotly is installed. |
| `python -m modeling.validate <run_dir>` | pandas | Re-checks a run's dashboard exports. |
| `python -m modeling.compare_topic_k --config <cfg> --k 8 11` | full pipeline dependencies | Compares topic clusterings at several k values for human review. Does not change the configured k. |
| `python -m modeling.label_review <run_dir> --proposals modeling/review/<run>_label_proposals.csv` | pandas | Builds `topic_label_review.csv` / `.md`: per topic, the automatic label, the recommended label, flags, five representative titles, coherence, and non-English share. Proposals are not applied; approved labels go in `modeling/configs/labels/<run>.csv` (with an optional `quality_flag` column). |
| `python -m modeling.build_handoff <run_dir>` | standard library | Assembles `data/processed/modeling/handoff/<run>/` (and a `.zip`): CSVs, figures, docs, and the starter, with a secret scan. |
| `python -m modeling.schema` | none | Regenerates `DATA_DICTIONARY.md` from `schema.py`, the single definition of every exported column. |

**For the visualization team:** start with [`VISUALIZATION_HANDOFF.md`](VISUALIZATION_HANDOFF.md) and [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). The standalone chart examples in `viz_starter/` need only pandas and plotly.

Run the tests (synthetic data, no network, no model download):

```bash
python -m unittest discover -s modeling/tests -t .
```

The Plotly tests in `test_interactive.py` are skipped when plotly is not installed.

### Available configurations

| Config | Input | Status |
|---|---|---|
| `tech_kaggle_2025.json` | Kaggle `kenzabz8/youtube-tech-channels` video CSV (scraped 2025-11-20), placed at `data/raw/kaggle/kenzabz8-youtube-tech-channels/youtube_tech_videos_20251120_133004.csv` | Runs today; topic k fixed at 11 after review; includes the baseline comparison |
| `tech_supabase_2026_11.json` | Supabase export, tech cohort, November 2026 API snapshots only | Needs a Supabase export |
| `science_math_supabase_2026_11.json` | Supabase export, science/math cohort, latest snapshot per video | Needs a Supabase export |

### Exporting Supabase (read-only)

```bash
python -m pip install "psycopg[binary]" python-dotenv
python -m modeling.export_supabase_tables --out data/raw/supabase/2026-11-30
```

The export reads `DATABASE_URL` from the repository's `.env` and never prints it. It writes the six tables (`channels`, `cohorts`, `cohort_channels`, `videos`, `channel_snapshots`, `video_snapshots`) as CSVs, plus `export_manifest.json` with row counts. The whole export runs in one `READ ONLY` transaction, so it cannot change the database, and every table comes from the same moment. The script then checks that each CSV's row count matches the database.

The science/math cohort exists **only** in Supabase: no CSV or public source for it is committed in this repository. Export it before the planned database deletion.

---

## Input schema

Every loader produces the same validated table, so the models don't care whether the data came from a CSV or Supabase.

| Column | Meaning |
|---|---|
| `video_id`, `channel_id`, `channel_name`, `title` | Identifiers and title |
| `published_at` | Publication time (UTC) |
| `duration` | ISO 8601 duration, e.g. `PT13M43S` |
| `view_count`, `like_count`, `comment_count` | Counts at observation time |
| `observed_at` | When the counts were measured (UTC; timestamps without a timezone are assumed to be UTC) |

- **A video CSV** maps its own column names to these through `input.column_map`.
- **A Supabase export** joins `videos` to each video's latest `video_snapshots` row. That row can optionally be restricted by `snapshot_sources` and `as_of_date`, and the videos are limited to one cohort via `cohort_channels`.

**Cleaning.** Nothing is dropped silently; every exclusion is counted in `run_manifest.json` → `data_quality`.
- **Removed:** rows with a missing ID, title, or duration; zero-length durations (livestream placeholders); missing or zero views; hidden likes or comments; negative counts; and videos published after the observation time.
- **Duplicate `video_id`s:** only the most recent observation is kept.
- **Optional publication-date window:** `filters.published_start` / `published_end`, both inclusive.
- **Flagged but kept:** likes or comments that exceed views.

---

## Method

### Features (performance model)

The six features come from the original research:

- `log_views`, `log_likes`, `log_comments`: `log(1 + count)`
- `like_rate`, `comment_rate`: likes or comments ÷ views, capped at 1
- `log_views_per_day`: `log(1 + views / age_days)`, where `age_days = observed_at − published_at`, with a minimum of 1 day

**Shorts** means duration under `filters.shorts_max_seconds` (default 180 s). Everything else is long-form.

### Topic model

1. Titles are turned into numbers with **all-MiniLM-L6-v2** (384 dimensions, normalized).
2. **K-means** groups the videos for every candidate `k`.
3. Each `k` is scored by cosine silhouette, Davies-Bouldin, inertia, and cluster sizes. All of these are saved in `topic_k_evaluation.csv`.
4. With `topics.k = "auto"`, the chosen `k` is the one with the **highest cosine silhouette among k whose smallest cluster has at least `min_cluster_size` videos**.
5. `reference_k` (8, the original research value) is always evaluated, even when it isn't chosen.

**Topic labels are never hardcoded to cluster numbers.** Cluster numbers change whenever the data, `k`, or seed change. For each run the pipeline writes:

- `auto_label`: the three most distinctive title terms (TF-IDF, cluster average minus overall average).
- `top_terms`, `representative_titles` (titles closest to the cluster center), and channel concentration (`top_channel`, `top_channel_share`).

**Manual labels** are kept separate. After a run, copy `topic_labels_template.csv` to `modeling/configs/labels/<run_name>.csv`, fill in `manual_label` (and optionally `review_note`), and re-run. Manual labels apply **only if the file's `fingerprint` matches the run**. The fingerprint is a hash of the video IDs, model, `k`, and seed, so stale labels are never applied to different clusters. In the exports:

- `topic_label` is the manual label if one exists, otherwise the automatic one.
- `topic_label_source` says which (`manual_review` or `automatic`).

### Performance model

Run separately for each format:

1. Standardize the six features.
2. Reduce them to three principal components with **PCA**.
3. Group the videos with **K-means** on those components.

The configured `k` (default 4, the original research value) is used. A sweep over `k_candidates` is saved in `performance_k_evaluation.csv`, along with the best-silhouette `k` for reference.

- **Ranks:** clusters are ranked by median views per day (1 = highest reach), separately for each format.
- **Profiles:** each cluster's median on each feature is expressed as a z-score against all videos of that format. Those profiles produce the plain-language `description`, for example "High reach, average engagement (most distinctive: higher comments, higher likes)".
  - Reach level is the average z-score of views and views per day.
  - Engagement level is the average z-score of like rate and comment rate.
  - A level is "high" at ≥ +0.5, "low" at ≤ −0.5, and "average" otherwise.

**A format subset is handled gracefully when it is too small or empty:**
- With no videos at all, its status is `absent` (e.g. a cohort with no Shorts).
- With fewer than `min_videos`, its status is `skipped`, and its videos keep topics but get no performance cluster.

### Two different PCAs

| | Performance PCA | Semantic PCA |
|---|---|---|
| Input | six standardized performance features | 384-dimensional title embeddings |
| Purpose | **part of the model**: K-means runs on these components | **visualization only**: the 2D semantic scatterplot |
| Columns | `perf_pc1..3` | `semantic_viz_x`, `semantic_viz_y` |
| Saved | variance and loadings in `performance_pca_*.csv` | variance in `run_manifest.json` |

The semantic map keeps only a few percent of the embedding variance. Use it as a picture, not as a measurement. Coordinates from different runs or cohorts are **not comparable**.

### Diagnostics

| Check | Method | Output |
|---|---|---|
| **Correlation** | Spearman correlation among the six features, overall and per format | `feature_correlations.csv` |
| **Outliers** | Robust z-score (median / MAD) above 3.5 on any feature. Flagged only, never removed. | `outlier_flags.csv`; `outlier_feature_count` in `videos.csv` |
| **Stability** | Adjusted Rand index (ARI) between runs with different seeds, and between the full fit and refits on random 80% subsamples | `stability.csv` |

ARI near 1 means the grouping is reproducible; near 0 means it's no better than chance.

### Baseline

With `baseline.enabled`, the original experimental model is reproduced on the same input:
- topics: `k = 8`, seed 42, all titled videos;
- performance: `k = 4`, seed 0, on the original date window.

It is then compared, matched on `video_id`, with:
- the refactored results, and
- the original experimental export (if `reference_assignments_path` is set).

Results go to `baseline_comparison.csv`.

---

## Outputs (`data/processed/modeling/<run_name>/`)

| File | Use it for |
|---|---|
| `videos.csv` | **One row per video.** Scatterplots, box/violin plots, tooltips, filters. |
| `topic_performance_matrix.csv` | Topic × performance-rank heatmaps and stacked bars (counts and % within topic, including zero cells). |
| `topic_performance_summary.csv` | Median and quartile views per day, and like rate, by format × topic. |
| `highest_reach_by_topic.csv` | One row per topic: per format, total videos, rank-1 count, and rank-1 % (`shorts_*`, `long_form_*`; a format with no videos of a topic is empty). |
| `topic_summary.csv` | One row per topic: labels, terms, representative titles, channel concentration. |
| `performance_profiles.csv` | One row per performance cluster: description, medians, z-score per feature. |
| `topic_k_evaluation.csv`, `performance_k_evaluation.csv` | How `k` was chosen. |
| `performance_pca_variance.csv`, `performance_pca_loadings.csv` | What the performance components mean. |
| `feature_correlations.csv`, `outlier_flags.csv`, `stability.csv` | Diagnostics. |
| `baseline_assignments.csv`, `baseline_comparison.csv` | Before/after comparison (when the baseline is enabled). |
| `topic_labels_template.csv` | Starting point for manual topic labels. |
| `run_manifest.json` | Config, data-quality counts, chosen `k` values and reasons, fingerprint, stability. |
| `figures/*.png`, `figures/*.html` | Static review figures and the interactive 3D views (see the table below). |
| `topic_k_comparison/` | Only after running `compare_topic_k`: per-k topic tables, a crosswalk between the k values, and which clusters split. |

### Recreating each figure from the exports (no retraining)

Every figure is a plot of the CSVs, so the visualization team can rebuild any of them, interactively, in any tool.

| Figure (in `figures/`) | Build it from | Columns / recipe |
|---|---|---|
| `performance_3d_{shorts,long_form}.png` / `.html`: 3D performance clusters | `videos.csv` | x/y/z = `perf_pc1`, `perf_pc2`, `perf_pc3`; color = `performance_rank` (ordinal); filter `video_format`; hover `title`, `channel_name`, `cohort`, `topic_label`, `performance_cluster`, `performance_description`, `views_per_day`. Centroid = mean of the three columns per cluster. Axis meaning: `performance_pca_loadings.csv`. |
| `semantic_map.png`: title semantics | `videos.csv` | x/y = `semantic_viz_x`, `semantic_viz_y` (visualization-only PCA); color = `topic_label`; size = `log_views_per_day`; one panel per `video_format`. |
| `topic_performance_{shorts,long_form}.png`: topic × rank heatmap | `topic_performance_matrix.csv` | rows = `topic_label`, columns = `performance_rank`, value = `pct_within_topic`, annotate `video_count`; filter `video_format`. |
| `highest_reach_by_topic.png`: highest-reach comparison | `highest_reach_by_topic.csv` | grouped bars per `topic_label`: `shorts_rank1_pct` vs `long_form_rank1_pct` (or filter the matrix to `performance_rank == 1`). |
| `reach_by_topic.png`: views-per-day box plots | `videos.csv` (or the quartiles in `topic_performance_summary.csv`) | `views_per_day` by `topic_label`, per `video_format`; log axis. |
| `like_rate_by_topic.png`: like-rate box plots | `videos.csv` (or `topic_performance_summary.csv`) | `like_rate_pct` by `topic_label`, per `video_format`. |
| `performance_profiles_{shorts,long_form}.png`: cluster profiles | `performance_profiles.csv` | rows = `performance_rank` + `description`; columns = `z_log_views` … `z_log_views_per_day`; diverging color centered at 0. |
| `topic_k_evaluation.png`, `performance_k_evaluation_*.png`: choosing k | `topic_k_evaluation.csv`, `performance_k_evaluation.csv` | silhouette, Davies-Bouldin, and inertia against `k`, as small multiples; mark `selected`. |
| `feature_correlations.png` | `feature_correlations.csv` | pivot `feature_a` × `feature_b` → `spearman`; filter `video_format`. |

Colors used in the static figures:
- **Topics:** the eight largest topics get fixed categorical colors; any further topics are gray "Other".
- **Performance rank:** an ordinal blue ramp (rank 1 darkest).
- **Z-scores and correlations:** a blue-to-orange scale with a gray midpoint.

Keep these conventions so the dashboard matches the review figures.

Every multi-cohort view should stack the per-cohort `videos.csv` files and filter or facet by `cohort`.

### Data dictionary

Every exported column (meaning, type, units, nullability, and comparability across cohorts and formats) is in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). It is generated from [`schema.py`](schema.py), so it always matches what the pipeline writes.

## Tech cohort results (`tech_kaggle_2025`)

These come from the 2025-11-20 Kaggle snapshot, published 2024-11-22 to 2026-11-17: 1,051 of 1,300 videos (270 Shorts, 781 long-form) from 118 channels.

**Baseline reproduced exactly.** The reproduced baseline matches the original experimental export with ARI 1.000 for both topics and performance ranks (1,051 videos matched on `video_id`).

**Topics.**
- `k = 11`, now fixed in the config after the review below (automatic selection also picked 11). Cosine silhouette rises slowly from 0.044 at `k = 4` to 0.099 at `k = 11`, and is 0.083 at the reference `k = 8`.
- Separation is weak at every `k`. Topics are useful groupings, not distinct categories.
- Seed stability is ARI ≈ 0.68.
- Agreement with the original `k = 8` topics is ARI 0.53, as expected when `k` differs.

**Performance.**
- PCA keeps 92% (Shorts) and 94% (long-form) of the variance.
- Silhouette is best at `k = 3`, but that solution has a 2-video Shorts cluster, so `k = 4` is kept.
- The four clusters read as:
  1. high reach;
  2. average;
  3. low reach;
  4. a small low-reach, high-engagement group (7 Shorts and 37 long-form videos, with unusually high like and comment rates).
- Ranks agree with the original model at ARI 0.997.
- The long-form clustering is reasonably stable (subsample ARI ≈ 0.84). The Shorts clustering is less stable on subsamples (minimum ARI 0.31) because its smallest cluster has only 7 videos.

**Topic × performance.** Gaming PC content is most often in the highest-reach rank (76% of its Shorts). AWS/cloud and data-science content are mostly in lower ranks. This matches the original research.

**k = 8 vs. k = 11 topics** (`python -m modeling.compare_topic_k ... --k 8 11`; same videos and seed; ARI 0.56):

- Seven of the eight k = 8 topics carry over almost unchanged: 80–99% of each lands in a single k = 11 topic. These are gaming PCs, Apple/mobile, AI agents, JavaScript, Python, hacking/cybersecurity, and AWS/cloud.
- All of the difference comes from one k = 8 catch-all, "data / coding / problem". It holds 355 videos (34% of the cohort) and is not dominated by any channel (its largest channel is 3%). k = 11 divides it into four groups that differ clearly in performance, though only two of them are coherent:

| k = 11 topic (automatic label → what it contains) | Videos from the catch-all | Coherence (`mean_silhouette`) | Median views/day | Median like rate |
|---|---:|---:|---:|---:|
| "software / job / tech": software careers and industry (mostly coherent) | 86 | 0.008 | 194 | 4.0% |
| "mini projeto / projeto / mini": non-English titles grouped by language (multilingual) | 51 (+11 from Apple/mobile) | 0.087 | 262 | 3.1% |
| "step / layer / network": **mixed**. Cisco networking, PLC automation, security labs, coding videos, and unrelated items | 151 | −0.046 | 66 | 3.5% |
| "data / data science / science": data science, SQL, LeetCode/DSA, **plus 9 off-topic high-school football videos** | 61 | 0.041 | 13 | 4.1% |

**Interpretation.**
- **Why k = 11 is kept.** The extra clusters are meaningful mainly because they separate two recognizable audiences: careers commentary, and non-English content. They also separate the low-reach data-science tutorials (median 13 views/day) from the rest of the mixed group. The resulting groups span a roughly 20× range in median reach.
- **Not every split is clean.** The networking/engineering group is still a catch-all; it is the only topic with negative coherence.
- **Not chosen by silhouette.** k = 11 is fixed in `tech_kaggle_2025.json` because of this review, not because of its silhouette score. Its silhouette (0.099) is only marginally above k = 8 (0.083), and both indicate weak separation. Automatic selection remains the default for other cohorts.

**Reviewed labels (approved 2026-11-30)** are applied through `modeling/configs/labels/tech_kaggle_2025.csv`. That file also sets `quality_flag`, so three topics are flagged in the exports (`topic_quality_flag`):
- **Topic 2, Mixed Technical Content:** `mixed`;
- **Topic 7, Data Science & Programming (Mixed):** `mixed;off_topic_content`. It includes 9 high-school football videos from the channel "Georgia Web Development";
- **Topic 8, Multilingual Tech Content:** `mixed;multilingual`.

The automatic labels and cluster assignments are unchanged (`auto_label` is kept). The semantic topics are **not** all cleanly separated.

## Limitations

- **Association only:** results describe associations, not causes. Channel audience size and video age are not controlled for.
- **Accumulated reach:** views per day is average accumulated reach over a video's lifetime, not current growth.
- **Weak topic separation:** even with reviewed labels, topics overlap. Topics 2, 7, and 8 are flagged as mixed.
- **Off-topic content:** 9 off-topic high-school football videos (channel "Georgia Web Development") sit in topic 7. They were kept for reproducibility; filter by channel to hide them.
- **English-focused model:** the embedding model is English-focused, so multilingual titles cluster together, e.g. the "mini projeto" topic.
- **Channel dominance:** a few channels can dominate a topic; check `top_channel_share`.
- **Approximate Shorts split:** "Shorts" is defined by duration under 180 s, not by YouTube's own label.
- **Snapshot age:** the tech results use a 2025 snapshot. The November 2026 Supabase snapshots require an export.
- **Cohort-specific scales:** cluster numbers, ranks, and semantic coordinates are specific to each run, format, and cohort.
