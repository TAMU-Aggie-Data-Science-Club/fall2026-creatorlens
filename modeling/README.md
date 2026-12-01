# CreatorLens modeling: video topics and performance

This folder turns one cohort of YouTube videos into two independent groupings per video:

1. **Topic cluster.** What the title is about, from sentence embeddings.
2. **Performance cluster.** How the video performed, from six engagement features. Fit separately for Shorts and long-form videos.

It then compares the two groupings and exports dashboard-ready CSVs, evaluation metrics, and review figures. The visualization team can build charts from the exports without retraining anything.

Everything is configured per cohort in `modeling/configs/*.json`. No paths, dates, cohort names, or cluster counts are hardcoded in the code.

### The four runs at a glance

| Run (`run_name`) | Role | Data | Status |
|---|---|---|---|
| `tech_kaggle_2025` | **Historical tech baseline** | Kaggle tech-channel snapshot, 2025-11-20; 1,051 videos | Final: baseline reproduced, 11 labels approved |
| `tech_supabase_2026_11` | **Current tech run** | Supabase export, snapshot 2026-11-30; 2,055 videos | Final: 10 labels approved (3 mixed, 3 channel-dominated) |
| `science_math_supabase_2026_11` | **Unfiltered science/math comparison** | Same export, all 130 registered channels; 1,825 videos | Kept only for comparison: about 39% of its videos are off-topic news |
| `science_math_filtered_2026_11` | **Primary science/math run** | Same export, reviewed channel filter; 840 videos | Final: 8 labels approved (2 flagged mixed) |
| `general_kaggle_2025_10_k18` | **General cohort (primary)** | Kaggle snapshot, 2025-10-21; 124,324 videos, single format | Final: topic k = 18, 18 labels approved (flags kept), 8 reviewed genre mappings, performance k = 4. License not verified. |
| `general_kaggle_2025_10` | General cohort, k = 12 (preserved comparison) | Same data and performance model | Superseded by k = 18 after review; automatic labels only, kept unchanged for reference |
| `gaming_kaggle_2025_10` | **Gaming subject cohort** | Validated selection from the general cohort; 7,634 videos | Final: topic k = 11, performance k = 4, 11 labels approved. Selection precision 92% |
| `sports_kaggle_2025_10` | **Sports subject cohort** | Validated selection; 2,668 videos | Final: k = 6, performance k = 4, 6 labels approved. Selection precision 84%, **below the 90% target** |
| `food_cooking_kaggle_2025_10` | **Food & Cooking subject cohort** | Validated selection; 1,737 videos | Final: k = 7, performance k = 4, 7 labels approved. Selection precision 89%, **below the 90% target** |

The two tech runs are separate models on different snapshots: their topic numbers and labels do not correspond. Use the filtered run, not the unfiltered one, for science/math results.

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
| `python -m modeling.relabel --config <cfg>` | pandas | Applies newly approved labels from the run's labels file to its existing CSVs (label columns only; no model is refit). Follow with `replot`, `label_review`, and `validate`. |
| `python -m modeling.replot <run_dir>` | pandas, matplotlib (plotly optional) | Rebuilds every figure, including the interactive 3D HTML, from the run's exported CSVs. Fits no model. The pipeline uses the same code, so figures always match the CSVs. |
| `python -m modeling.cohort_audit --config <cfg>` | pandas | Before modeling a Supabase export: writes `exclusions.csv` (every step from registered to modeled videos), `channel_coverage.csv` (why each registered channel is or isn't modeled), `feature_checks.csv`, and `data_quality_report.md` into the run folder. `build_handoff` adds them to the package under `quality/`, with a generated `COHORT_SUMMARY.md`. |

**For the visualization team:** start with [`VISUALIZATION_HANDOFF.md`](VISUALIZATION_HANDOFF.md) and [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). The standalone chart examples in `viz_starter/` need only pandas and plotly.

Run the tests (synthetic data, no network, no model download):

```bash
python -m unittest discover -s modeling/tests -t .
```

The Plotly tests in `test_interactive.py` are skipped when plotly is not installed.

### Available configurations

| Config | Input | Status |
|---|---|---|
| `tech_kaggle_2025.json` | Kaggle `kenzabz8/youtube-tech-channels` video CSV (scraped 2025-11-20), placed at `data/raw/kaggle/kenzabz8-youtube-tech-channels/youtube_tech_videos_20251120_133004.csv` | Historical baseline. Topic k fixed at 11 after review; includes the baseline comparison. |
| `tech_supabase_2026_11.json` | Export `data/raw/supabase/2026-11-30`, tech cohort: API snapshots from exactly 2026-11-30, published 2024-11-30 to 2026-11-23 | Current tech run. Topic k automatic (10), performance k = 4. |
| `science_math_supabase_2026_11.json` | Same export and selection rule, science/math cohort, all registered channels | Unfiltered comparison only. |
| `science_math_filtered_2026_11.json` | Same as above plus `input.channel_filter_path` = `modeling/configs/channel_filters/science_math_channels_2026_11.csv` | Primary science/math run. Topic k fixed at 8, performance k = 3 (see results). |
| `general_kaggle_2025_10.json` | Export `data/raw/supabase/2026-11-30`, cohort `youtube_general_videos`, Kaggle observation of 2025-10-21 only, 7–730 days old at observation, no format split | k = 12 comparison run, preserved (see "General cohort" below) |
| `general_kaggle_2025_10_k18.json` | Same as above with `topics.k` = 18, `topics.manual_labels_path`, and `topics.genre_mapping_path` = `modeling/configs/labels/general_kaggle_2025_10_k18_genres.csv` | **Primary general run.** Topic k fixed at 18, performance k = 4 (see results). |
| `gaming_kaggle_2025_10.json`, `sports_kaggle_2025_10.json`, `food_cooking_kaggle_2025_10.json` | Same export and rules as the general run plus `input.video_filter_path` (a frozen subject selection) and `input.video_filter_sha256` | Subject cohorts (see "Subject cohorts" below). Topic k fixed after review (11 / 6 / 7), performance k = 4, labels in `modeling/configs/labels/`. |

### Channel filter (science/math)

`input.channel_filter_path` points to a reviewed classification of **every** registered channel: `channel_id`, `channel_name`, `decision` (`include` or `exclude`), `category`, `reviewed_individually`, and `reason`.
- **Applied at load time.** Channels marked `exclude` are left out when the data is loaded; the Supabase export and cohort membership are never changed.
- **Fails closed.** The loader refuses to run if any loaded channel is missing from the file, so a channel added to the cohort later must be reviewed before it can be modeled.
- **Counted in the audit.** The audit reports filtered videos as their own step, by category.

The science/math classification includes channels about traditional science and mathematics, and channels that apply scientific research in practice (e.g. exercise science, applied agronomy, meteorology). It excludes:
- news and politics;
- entertainment and lifestyle;
- unrelated product marketing;
- unsupported pseudoscientific claims.

It has 84 include and 46 exclude decisions; 12 borderline channels were reviewed individually.

### Supabase snapshot selection

Supabase configs set `input.snapshot_date` so every video is observed on **one collection day**. Without it, the loader would take each video's latest snapshot from any source. That would mix the 2025 Kaggle rows, the 2026-11-12 seed CSV, and November API snapshots. `snapshot_sources` accepts both collectors' labels (`youtube_api`, `youtube_api:science_math`), because a video's daily row carries whichever collector wrote it. The publication window ends 7 days before the snapshot so first-week spikes don't dominate `views_per_day`.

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

## Results: historical tech baseline (`tech_kaggle_2025`)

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

## Results: current tech run (`tech_supabase_2026_11`)

From the 2026-11-30 Supabase snapshot, published 2024-11-30 to 2026-11-23: **2,055 videos** (772 Shorts, 1,283 long-form) from 117 of 130 registered channels. Every exclusion is listed in `quality/exclusions.csv`.

- **Topics: k = 10**, chosen automatically (best cosine silhouette, 0.087, with every topic at least 15 videos). Stability is 0.65 across restarts and 0.66 across subsamples.
  - **Labels (approved 2026-11-30)** are in `modeling/configs/labels/tech_supabase_2026_11.csv`. They were applied with `python -m modeling.relabel`, which rewrites only the label columns, so the clustering was not refit.

| # | Label | Videos | Flag |
|---|---|---:|---|
| 0 | Mobile Devices & Gadget Reviews (mixed) | 258 | `mixed` |
| 1 | Mixed Software, IT & Careers | 350 | `mixed` |
| 2 | Ethical Hacking & Cybersecurity | 138 | |
| 3 | Gaming PCs & Hardware | 187 | `channel_dominated` |
| 4 | Tech Industry & Business News | 170 | `channel_dominated` (Bloomberg Tech, 53%) |
| 5 | AI & AI Agents | 266 | |
| 6 | Mixed Short-Form & Miscellaneous Content | 336 | `mixed;off_topic_content` (includes 11 football videos) |
| 7 | AWS & Cloud Computing | 131 | `channel_dominated` |
| 8 | JavaScript & Web Development | 89 | |
| 9 | Python Programming | 130 | |

- **Performance: k = 4 per format,** kept from the original research. The tech clustering was not re-tuned.

| Format | Silhouette | Davies-Bouldin | PCA variance kept | Stability (restarts / subsamples) |
|---|---:|---:|---:|---|
| Long-form | 0.336 | 0.983 | 96% | 0.95 / 0.90 |
| Shorts | 0.364 | 0.931 | 92% | 0.83 / 0.72. **Unstable:** the worst restart agrees only 0.37, because the smallest group has 17 videos |

- **Age.** Views per day falls with video age (rank correlation −0.44), so performance ranks partly reflect age. See `COHORT_SUMMARY.md`.

## Results: unfiltered science/math comparison (`science_math_supabase_2026_11`)

**For comparison only.** All 130 registered channels: 1,825 videos.
- **Off-topic content.** About 39% of the videos are news and politics, mostly TRT World (296 videos) and the Nepali-language Sagarmatha TV (253). Four of its 10 topics are news. Entertainment and product channels add more off-topic content.
- **Why this run is kept.** It shows why the channel filter was needed. Do not use it for science/math conclusions.

## Results: primary science/math run (`science_math_filtered_2026_11`)

Same snapshot, window, and minimum age as the other Supabase runs, plus the reviewed channel filter.
- **Size:** 840 videos (126 Shorts, 714 long-form) from 77 channels.
- **Filter step:** the filter removed 1,288 snapshot-selected videos: news/politics 805, entertainment/lifestyle 276, borderline channels excluded on review 96, product marketing 59, pseudoscience 52.

**Topics: k = 8, fixed after review.**
- **Why not silhouette.** Silhouette is nearly flat across k = 3–12 (0.037–0.048), so it cannot choose k.
- **The stability trade-off.** Only k = 3 is stable (0.88 across restarts), but half its videos fall in one incoherent catch-all. Every k from 4 to 14 is similarly unstable (0.33–0.49). k = 8 gives recognizable science subjects and is the research's reference value.
- **At k = 8:** silhouette 0.038, Davies-Bouldin 4.77, topic sizes 63–173, stability 0.44 (restarts) and 0.37 (subsamples).
- **Topic assignments are unstable.** Re-running would move many videos between neighboring topics. Treat topics as exploratory groupings.
- **Labels (approved 2026-11-30)** are in `modeling/configs/labels/science_math_filtered_2026_11.csv`.

| # | Label | Videos | Flag |
|---|---|---:|---|
| 0 | Astronomy & Space Science | 99 | |
| 1 | Mathematics & AI in Science | 63 | |
| 2 | Health, Medicine & Life-Science Podcasts (mixed) | 173 | `mixed` |
| 3 | Wildlife, Fish & Natural History | 100 | |
| 4 | Energy, Climate & Agriculture | 87 | |
| 5 | Physics, Chemistry & Math Explainers (mixed) | 146 | `mixed` |
| 6 | Spaceflight & Rockets | 92 | |
| 7 | Physics & Cosmology | 80 | |

**Performance: k = 3 per format** (was 4 in the unfiltered run). k = 3 has the best silhouette in both formats.

| Format | Silhouette | Davies-Bouldin | PCA variance kept | Stability (restarts / subsamples) | Groups |
|---|---:|---:|---:|---|---|
| Long-form | 0.479 | 0.936 | 98% | 0.997 / 0.981 | High reach 405, engaged niche 73, low reach 236 |
| Shorts | 0.415 | 1.072 | 95% | 0.78 / 0.81 (worst subsample 0.28) | High reach 66, engaged niche 17, low reach 43 |

- **Shorts alternative.** For Shorts, k = 2 would be more stable but less informative.
- **Age.** The engaged-niche groups are much older (median 144–152 days, against 31–47 for the other groups). Views per day falls with age (rank correlation −0.22 overall, −0.47 for Shorts).
- **Example association (not causation):** in long-form, spaceflight (73%) and physics & cosmology (66%) are most often in the highest-reach group; health podcasts (44%) least often.

## General cohort (`youtube_general_videos`): provenance, settings, and results

**Status: finalized.** The primary run is `general_kaggle_2025_10_k18` (`modeling/configs/general_kaggle_2025_10_k18.json`); the earlier k = 12 run (`general_kaggle_2025_10`) is kept unchanged for comparison. Use of this dataset for CreatorLens was confirmed by the project PM on 2026-11-30.

### Provenance

| Item | What is known (from the offline export `data/raw/supabase/2026-11-30/`) |
|---|---|
| Cohort | `youtube_general_videos`: 15,863 registered channels, 158,311 videos |
| Source label | `kaggle:xtitanixx/youtube-videos` (as recorded in `video_snapshots.source`); 155,669 snapshot rows |
| Observation date | 2025-10-21, stored as a date only (no scrape time; the raw scrape timestamp is empty) |
| Collection design | Most channels have exactly 10 videos (82% of eligible channels), mostly recent uploads: a channel's oldest video is typically about 3 months old. This favors young videos. |
| Fields present | Title, publication time, channel name, views, likes, comments |
| Fields missing | Duration for 96% of videos; category, tags, and video descriptions do not exist; channel descriptions for 98% of channels |
| **License** | **Not verified.** No license or terms of use are recorded in this repository. The source's terms (and whether redistribution of derived data is allowed) still need to be checked on the dataset's page before anything derived from it is published. |
| Other sources in this cohort, not used | 2026 API tracking of 296 general-only channels, observed only 2026-11-15 to 2026-11-20, which is undocumented; `youtube_api` and `youtube_api:science_math` snapshots of 61 channels shared with tech and science/math; and an undocumented channel-level source `yasue:youtube_learning_channels` (2026-10-01). |

The source is registered in [`DATA.md`](../DATA.md) with PM-approved use and the license and redistribution permissions marked **not verified**.

### How the general run differs

| Setting | Value | Why |
|---|---|---|
| Snapshot | `kaggle:xtitanixx/youtube-videos` on 2025-10-21 only | One consistent observation; the partial 2026 tracking is excluded |
| Age window | `filters.min_age_days` = 7, `filters.max_age_days` = 730, measured from each video's own observation | Same two-year, at-least-7-days rule as the other cohorts, re-anchored because this snapshot is a year older |
| Format | `filters.split_formats` = false, `filters.require_duration` = false | Duration is known for about 1% of eligible videos, so every video is in the single format `All videos` |
| Performance features | `log_views`, `log_likes`, `like_rate`, `log_views_per_day` | Views and likes are the primary metrics. Comments are reported separately in `comment_quality_by_topic.csv` because disabled comments are stored as zero (about 80% of children's titles have zero comments vs. 15% overall). |
| Topics | k = 18 (fixed after review of the `auto` sweep over 10–30, minimum topic size 200) | Broad subjects are explored from titles; there are no predefined categories. k was chosen by stability and interpretability review, as for science/math. |
| Silhouette and coherence | Computed on a 20,000-video sample | Full computation is quadratic (124k videos) |
| Scatter figures | `max_plot_points` = 20,000 | Semantic map, 3D PNG, and interactive HTML are drawn from a stratified sample and say so. All statistics use every video. |

**Uncertain content stays identifiable.** The label review automatically flags these, and reviewed labels can add `mixed` or `off_topic_content`:
- `low_coherence`: topics whose titles fit other topics about as well as their own;
- `multilingual`: topics with at least 30% non-English titles;
- `channel_dominated`: topics where one channel supplies at least 30% of the videos.

The audit (`cohort_audit`) reports the share of non-English titles, `#shorts` titles, duration coverage, videos per channel, and the children's-content zero-comment check.

**Not comparable with tech or science/math.** General was observed a year earlier, is sampled as recent uploads, and has no format split. Its views per day, ranks, and topics must not be compared directly with the other cohorts.

### Results (`general_kaggle_2025_10_k18`)

- **Topics, k = 18:** cosine silhouette 0.035 (weak separation, as in every cohort); stability 0.90 across seeds, 0.71 across subsamples. Sizes are 3,913–11,295 videos. All 18 labels are approved. Flags are kept: 4 topics are `mixed`, 4 `multilingual`, and 4 `low_coherence`.
- **Semantic topics vs. genres:** a topic is a cluster of similar titles, not a genre. After review, 8 topics map to a reviewed genre (`genre_category`): Music, Automotive, Food & Cooking, Sports, and Gaming (high confidence); Film, TV & Shows, Animals & Pets, and Kids & Family (medium). Together they hold 53,020 videos.
- **The other 10 topics (71,304 videos) are shown as `Mixed / Unclassified`.** This is a display bucket, not a genre: 4 topics are mixed-subject, 4 are grouped by language, and 2 by title format (`#shorts` tags; dates and announcements). `genre_category_type` says which. Per-genre totals are in `genre_summary.csv`.
- **Performance, k = 4,** on the four features: silhouette 0.337, Davies-Bouldin 0.945, PCA keeps 99% of the variance, stability 0.99 / 0.98. Assignments are identical to the k = 12 run.
- **Applied without refitting:** labels and genres were added with `python -m modeling.relabel`. Cluster assignments and every other column are unchanged.
- **Limitations specific to this cohort:**
  - a single 2025 third-party snapshot whose license is unverified;
  - duration is known for 1.0% of modeled videos, so there is no Shorts / long-form split;
  - multilingual titles with an English-centred title model;
  - not directly comparable with the 2026 tech and science/math cohorts.

## Subject cohorts (Gaming, Sports, Food & Cooking)

**Status: finalized.** Selections frozen, models trained, all 24 topic labels approved (flags kept), and handoffs built. Each cohort is a reviewed selection of videos from the general cohort (same 2025-10-21 Kaggle observation, same 7–730-day age window, no format split) with its **own** topic and performance models.

### How videos are selected

`python -m modeling.subject_select run modeling/configs/subjects/gaming.json modeling/configs/subjects/sports.json modeling/configs/subjects/food_cooking.json`

Every rule is in `modeling/configs/subjects/<subject>.json` (definition, keywords, exclusions, thresholds). For each video of the general k = 18 run the selector computes:

- **Specific keywords** (named games, leagues, teams, dishes, "recipe" in many languages) and generic ones ("gaming", "highlights", "food"), which only support other evidence. Latin-script terms match whole words (`boxing` never matches "unboxing").
- **Similarity** of the title to the subject's general topic. It never counts on its own.
- **Channel evidence:** most of the channel's *other* videos have specific keywords. It never uses topic assignments, so it is independent of the topic signal.
- **Exclusions** for content outside the definition (e.g. kids' animation, music, sponsor content, gardening), and one primary subject per video (sports and driving video games go to Gaming).

Sports and Food also require a specific keyword or channel evidence (`rule.require_any`).

**Validation.** Sampled videos (about 150 selected plus about 100 not selected per round, stratified by evidence) were judged blind from title and channel by one reviewer; judgments are in `modeling/review/subject_validation/`. Rules were revised on development rounds and then **measured on a fresh round drawn under the final rule**; rounds used for tuning are never counted. Estimates are design-weighted, with stratified-bootstrap 95% intervals. The selection report for each subject is `data/processed/modeling/subject_selection/<subject>/selection_report.md`.

| Cohort | Videos | Channels | Precision (95% CI) | Precision if borderline counts | Recall (95% CI) | Review rounds (development + measured) |
|---|---:|---:|---:|---:|---:|---|
| Gaming | 7,634 | 1,694 | **92.2%** (86.6–96.9%) | 95.6% | 55% (38–76%) | 2 + 1 |
| Sports | 2,668 | 695 | **83.8%** (77.0–90.2%) | 90.9% | 28% (16–56%) | 2 + 1 |
| Food & Cooking | 1,737 | 532 | **89.4%** (82.7–95.3%) | 94.5% | 45% (36–59%) | 2 + 1 |

Only Gaming meets the 90% precision target, and only on its point estimate (its 95% interval reaches 86.6%); Sports and Food do not. Recall is low by design (precision was prioritised), so the cohorts describe the selected videos, not every video on the subject. The recall intervals understate uncertainty from the large, sparsely reviewed pool of videos with no evidence. Known selection errors are listed in each subject config (`known_selection_errors`) and in each cohort summary.

### Frozen selections

The selected IDs are frozen in `modeling/configs/subjects/selection_lock.json` (count, SHA-256, rule config, measured quality), with a read-only copy next to each selection file. Run configs carry `input.video_filter_sha256`, so a run fails if its selection file changes. Re-running the selector never overwrites a frozen selection: a different result is written to `selected_video_ids.candidate.csv`.

### Models (approved)

| Cohort | Topic k | Topic stability (seeds / subsamples) | Performance | Notes |
|---|---:|---|---|---|
| Gaming | 11 | 0.72 / 0.80 | k = 4, silhouette 0.33, stability 0.99 | Topics follow games and platforms; one mixed catch-all, one Spanish/Portuguese-language topic |
| Sports | 6 | 0.97 / 0.87 | k = 4, silhouette 0.33, stability 1.00 | Cricket, NBA, combat sports & pro wrestling, football, North American leagues, mixed "other sports" |
| Food & Cooking | 7 | 0.73 / 0.62 | k = 4, silhouette 0.35, stability 0.97 | Weakest model: three low-coherence topics and two grouped partly by language or format |

### Approved topic labels

Flags: `mixed` (several subjects), `multilingual` (grouped largely by language), `low_coherence` (titles fit other topics about as well), `off_topic_content` (contains known selection errors).

**Gaming** (`gaming_kaggle_2025_10`)

| # | Label | Videos | Coherence | Flags |
|---|---|---:|---:|---|
| 0 | Other Games: RPGs, Live-Service & Indie (mixed) | 1,241 | -0.047 | mixed, low_coherence |
| 1 | Roblox & Steal a Brainrot | 523 | 0.165 |  |
| 2 | GTA: GTA V, Online, RP & GTA 6 News | 462 | 0.165 |  |
| 3 | Minecraft | 1,201 | 0.177 |  |
| 4 | Sports Video Games: EA FC, Madden & NBA 2K | 338 | 0.085 |  |
| 5 | Story & Horror Game Walkthroughs (Ghost of Yōtei-led) | 857 | 0.060 |  |
| 6 | Nintendo, Mario & General Gameplay (mixed) | 1,142 | 0.021 | mixed |
| 7 | Spanish & Portuguese-Language Gaming (Roblox, Minecraft, GTA) | 430 | 0.121 | multilingual |
| 8 | Fortnite | 528 | 0.172 |  |
| 9 | Shooters: Call of Duty & Battlefield | 387 | 0.142 |  |
| 10 | Free Fire, Mobile Gaming & Gaming Shorts (mixed) | 525 | 0.051 | mixed |

**Sports** (`sports_kaggle_2025_10`)

| # | Label | Videos | Coherence | Flags |
|---|---|---:|---:|---|
| 0 | Cricket (India-focused) | 397 | 0.201 |  |
| 1 | NBA & Basketball | 380 | 0.168 |  |
| 2 | Other Sports: Action Sports, Gymnastics, Strength & More (mixed) | 464 | -0.018 | mixed, low_coherence |
| 3 | Combat Sports & Pro Wrestling (UFC, MMA, Boxing, WWE) | 392 | 0.116 |  |
| 4 | Football / Soccer (Clubs, Messi & Ronaldo) | 749 | 0.104 |  |
| 5 | NFL & Other North American Leagues (mixed) | 286 | 0.069 | mixed |

**Food & Cooking** (`food_cooking_kaggle_2025_10`)

| # | Label | Videos | Coherence | Flags |
|---|---|---:|---:|---|
| 0 | Meat, BBQ & Street Food (mixed) | 320 | -0.014 | mixed, low_coherence |
| 1 | Short Food Clips & Quick Recipes (format-based) | 234 | 0.052 | mixed, multilingual |
| 2 | Indian & South Asian Home Recipes | 391 | 0.218 | multilingual |
| 3 | Mukbang, MasterChef & Other Non-English Food Videos (mixed) | 112 | -0.026 | mixed, multilingual, low_coherence |
| 4 | Cakes & Dessert Decorating | 146 | 0.281 |  |
| 5 | Korean & ASMR Mukbang | 133 | 0.114 | multilingual |
| 6 | General Recipe Videos (mixed) | 401 | -0.006 | mixed, low_coherence, off_topic_content |

**Limitations specific to these cohorts:**
- the same 2025 third-party snapshot (license unverified) and no Shorts / long-form split as the general cohort;
- not comparable with the 2026 technology and science/math cohorts;
- performance ranks come from each cohort's own model and are not comparable with the general model or across subjects;
- selection precision below 90% for Sports and Food.

### Smoke testing

`input.max_videos` keeps a fixed random sample of the loaded videos. It is for smoke tests only and is never set in a real config.

## Limitations

- **Association only.** Results describe associations, not causes. Channel audience size is not controlled for.
- **Views per day is lifetime average reach, not growth.** It depends on video age, so newer and older videos are not directly comparable.
  - Tech: rank correlation with age −0.44.
  - Filtered science/math: −0.22 overall, −0.47 for Shorts.
  - Ranks partly reflect age; each package's `COHORT_SUMMARY.md` has a per-rank age check.
- **"Shorts" means duration under 180 s,** not YouTube's official Shorts flag (the API does not provide it). In science/math most "Shorts" are short regular uploads (median 104–134 s), because the collector skipped real Shorts.
- **Weak topic separation everywhere** (silhouette below 0.15 in every run). Several topics are flagged as mixed.
  - **Filtered science/math topics are also unstable** (0.44 across restarts). Exact assignments can change on re-runs.
- **Small groups.** Some topic/format cells have fewer than 10 videos (e.g. science/math Shorts), so their percentages are unreliable. The figures mark them with `*`.
- **Off-topic content inside included channels** is not filtered video by video. Examples: 11 football videos in the tech Supabase run, and exam-prep batches in science/math topic 5.
- **Language.** The embedding model is English-focused, so non-English titles may group by language.
- **Selected cohorts.** Each cohort is a chosen list of about 130 channels, not a sample of all of YouTube.
- **Re-run noise.** Re-running a model can change unselected k-evaluation values in the seventh significant digit (float32 arithmetic). Selected results and assignments are unchanged.
