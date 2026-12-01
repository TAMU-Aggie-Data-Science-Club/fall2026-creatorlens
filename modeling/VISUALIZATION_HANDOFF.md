# CreatorLens modeling: visualization handoff guide

This guide is for the visualization and dashboard team. You do **not** need to know machine learning or run any model. Everything you need is already in CSV files.

The guide is organized by chart. For each one it says:
- what question the chart answers;
- which file and columns to use;
- how to read the result;
- what *not* to conclude from it.

> **Which cohort?** Every package contains this same guide. Its worked examples, numbers, and the "Topic labels" and "Data-quality" sections describe the historical **tech Kaggle 2025** baseline. For the cohort in *your* package (its counts, chosen k, scores, label status, flagged topics, and age check) read **`COHORT_SUMMARY.md`** in the same folder. There are eight runs:
>
> | Package | Role | Use it for |
> |---|---|---|
> | `tech_kaggle_2025` | Historical tech baseline (2025 snapshot) | The original research comparison |
> | `tech_supabase_2026_11` | Current tech run (2026-11-30 snapshot) | Current tech charts |
> | `science_math_filtered_2026_11` | **Primary** science/math run (reviewed channel filter) | Science/math charts |
> | `science_math_supabase_2026_11` | Unfiltered science/math comparison | Comparison only: about 39% off-topic news |
> | `general_kaggle_2025_10_k18` | General YouTube cohort (2025 Kaggle snapshot, one format) | General charts; genre view via `genre_category` |
> | `gaming_kaggle_2025_10` | Gaming subject cohort (selected from the general cohort) | Gaming charts |
> | `sports_kaggle_2025_10` | Sports subject cohort (selection precision about 84%) | Sports charts |
> | `food_cooking_kaggle_2025_10` | Food & Cooking subject cohort (selection precision about 89%) | Food & Cooking charts |
>
> **Paths.** In the handoff folder, CSVs are in `csv/`, figures in `figures/`, and the starter script in `starter/`. In the repository, the same files are produced in `data/processed/modeling/<run_name>/`.
>
> Every column is defined in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md), with type, units, whether it can be empty, and whether it can be compared across cohorts and formats.

---

## QUICK_START

**What you need:** Python 3.10+ and two packages.

```bash
pip install pandas plotly        # or: pip install -r starter/requirements.txt
```

**1. Look first.**
- Open any `figures/*.html` in a browser (needs internet; Plotly loads from its CDN) to rotate, zoom, and hover.
- Or open the static `figures/*.png` images.

**2. Rebuild all interactive charts from the CSVs** (from inside the handoff folder):

```bash
python starter/starter_charts.py --data csv --out my_charts
```

This writes one HTML file per chart into `my_charts/`. It runs in a couple of seconds and touches no model.

**3. Use one chart in your own code or in Streamlit:**

```python
import sys
sys.path.insert(0, "starter")
import starter_charts as sc

tables = sc.load("csv")                                   # dict: file name -> DataFrame
fig = sc.fig_semantic_map(tables["videos.csv"])           # any fig_* function returns a Plotly figure
fig.show()                                                # or, in Streamlit: st.plotly_chart(fig)
```

**4. Build your own chart.** Read the CSV with pandas and follow the "columns to use" table in the chart's section below.

**Chart functions in the starter:**

| Function | Arguments |
|---|---|
| `fig_performance_3d` | `videos`, `video_format`, optional `variance` (adds % of variance to the axes) |
| `fig_semantic_map` | `videos`, optional `video_format` |
| `fig_topic_performance_heatmap` | `matrix`, `video_format` |
| `fig_profile_heatmap` | `profiles`, `video_format` |
| `fig_distribution` | `videos`, a column name, `log_x` |
| `fig_highest_reach` | `highest` |
| `fig_k_evaluation` | an evaluation table, the silhouette column name, a title |

---

### Conventions in every figure

- **Footer.** Every PNG has a small footer naming the run, the cohort, and whether topic labels are reviewed or automatic. A figure shared on its own can't be mistaken for another cohort's.
- **Sample sizes.** Group sizes are shown wherever a percentage or distribution is drawn: `[n videos]` on heatmap rows, `n=` on bars and boxes. Groups with fewer than 10 videos are marked `*`, and their percentages are unreliable.
- **Explained variance.** 3D performance axes show how much of the variance each component keeps; the semantic map's subtitle says how little the 2D map keeps.

## Six things not to mix up

| Don't confuse… | …with | The difference |
|---|---|---|
| **Semantic topics** (`topic_cluster`, `topic_label`) | **Performance groups** (`performance_cluster`, `performance_rank`) | Topics group videos by **what the title is about**. Performance groups group videos by **how the numbers look** (views, likes, comments, rates, views per day). They come from two separate models; a video has one of each, and comparing them is the point of the topic × performance charts. |
| **Performance PCA** (`perf_pc1`, `perf_pc2`, `perf_pc3`) | **Semantic map coordinates** (`semantic_viz_x`, `semantic_viz_y`) | The performance PCA is **part of the model**: the performance groups were found in exactly these three coordinates. The semantic coordinates are a **picture only**: a flattening of title meaning that keeps about 8% of the information and was never used to form topics. |
| **Views per day** (`views_per_day`) | **Growth over time** | Views per day is `view_count / age_days`: the **average over the video's whole life**, measured once. It is not how fast a video or channel is growing now. Real growth needs repeated snapshots. The Supabase export does contain daily November 2026 snapshots, but every run here uses **one observation day per video**, so none of them measures growth. |
| **Reach** | **Engagement** | Reach is how many people saw it: `view_count`, `views_per_day`. Engagement is how much viewers reacted *per view*: `like_rate_pct`, `comment_rate_pct`. A video can have huge reach and ordinary engagement, or the reverse. |
| **Cluster numbers** (`topic_cluster`, `performance_cluster`) | **Performance rank** (`performance_rank`) | Cluster numbers are **arbitrary IDs**: "cluster 0" is not better or first, and the numbers change if the model is re-run. `performance_rank` is **ordered**: 1 = the group with the highest median views per day *within that format*. Always show ranks and labels, never raw cluster numbers. |
| **Reviewed labels** (`topic_label_source` = `manual_review`) | **Automatic labels** (`automatic`) | All three primary runs (tech Kaggle 2025, tech Supabase 2026-11, filtered science/math) have reviewed, approved labels. Automatic labels (three title words, e.g. "gaming / pc / gaming pc") appear only in the unfiltered science/math comparison. Every figure's footer says which kind it shows. |

---

## 1. 3D performance groups

**Question:** How do videos cluster by performance, and how distinct are the groups?

**File:** `csv/videos.csv`, filtered to one `video_format`. Ready-made versions:
- `figures/performance_3d_shorts.html` and `figures/performance_3d_long_form.html` (interactive);
- `figures/performance_3d_*.png` (static).

| Role | Column(s) |
|---|---|
| x, y, z axes | `perf_pc1`, `perf_pc2`, `perf_pc3` |
| Color | `performance_rank` (ordered: darkest = rank 1), labeled with `performance_description` |
| Filter | `video_format` (required: never mix formats in one 3D plot), `topic_label`, `cohort` |
| Hover | `title`, `channel_name`, `topic_label`, `topic_quality_flag`, `performance_cluster`, `views_per_day`, `like_rate_pct`, `performance_description` |
| Size | none (keep points equal) |
| Group centers | mean of `perf_pc1`, `perf_pc2`, `perf_pc3` per `performance_rank` |

**How to read it.** Each dot is a video. Videos close together have similar performance numbers. The axes are combinations of the six measurements, explained in `csv/performance_pca_loadings.csv`. In the tech cohort:
- **Axis 1 (`perf_pc1`)** is mostly **overall size**: views, likes, comments and views per day all load around +0.44 to +0.52. Further right means bigger.
- **Axis 2 (`perf_pc2`)** is mostly **engagement rate**: like rate and comment rate.
- **Axis 3 (`perf_pc3`)** contrasts like rate against comment rate.

Together the three axes keep 92% (Shorts) and 94% (long-form) of the information, per `csv/performance_pca_variance.csv`.

**Don't conclude:**
- **"The groups are completely separate."** They touch; K-means always draws boundaries, even through continuous data.
- **"Rank 1 Shorts and rank 1 long-form are the same level."** Each format is ranked separately.
- **"The axes are views and likes."** Each axis is a mix; check the loadings.
- **"A small group is a stable finding."** The smallest Shorts group has only 7 videos and is the least stable (see `csv/stability.csv`).

---

## 2. Semantic map (what videos are about)

**Question:** Which videos talk about similar things, and where does the high-reach content sit?

**File:** `csv/videos.csv`. Static version: `figures/semantic_map.png`.

| Role | Column(s) |
|---|---|
| x, y axes | `semantic_viz_x`, `semantic_viz_y` |
| Color | `topic_label` (the largest 8 topics get colors; others gray) |
| Size | `log_views_per_day` (bigger = more reach). Use the log column, not raw `views_per_day`, or a few viral videos dwarf everything. |
| Filter / facet | `video_format`, `topic_label`, `performance_rank`, `cohort` |
| Hover | `title`, `channel_name`, `topic_label`, `topic_quality_flag`, `views_per_day`, `performance_rank` |

**How to read it.** Dots close together have titles with similar meaning. Colors show which topic each video was assigned to. Large dots are high-reach videos.

In the tech cohort, gaming PC builds and AI form clearly separate regions. Many coding and career topics overlap in the middle.

**Don't conclude:**
- **"The distance between dots is exact."** This flattening keeps only about 8% of the meaning (4.8% + 3.5%; see `run_manifest.json`). Two dots can look close here but be far apart in reality.
- **"The x and y axes mean something."** They have no fixed meaning; don't label them "technical vs. casual", etc.
- **"Coordinates can be compared between cohorts."** Never compare coordinates across cohorts or across re-runs.
- **"Topics have hard edges."** Colors overlap because topics are fuzzy. Topics 2, 7, and 8 are flagged as mixed (see "Topic labels and flagged topics"). Never present the topics as cleanly separated categories.

---

## 3. Topic × performance heatmap

**Question:** For each topic, what share of its videos lands in each performance rank?

**File:** `csv/topic_performance_matrix.csv` (one row per topic × rank × format, empty cells included). Static versions: `figures/topic_performance_shorts.png` and `figures/topic_performance_long_form.png`.

| Role | Column(s) |
|---|---|
| Rows | `topic_label` |
| Columns | `performance_rank` (1 = highest reach) |
| Cell color | `pct_within_topic` (0-100) |
| Cell text / hover | `pct_within_topic` and `video_count`; row size `topic_total_videos` |
| Filter | `video_format` (one heatmap per format) |

**How to read it.** Read across a row: it sums to 100%. Example: in Shorts, 76% of gaming-PC Shorts are in rank 1 (highest reach), while 93% of AWS/cloud Shorts are in rank 3. Mark the rows for flagged topics (2, 7, 8; join `topic_cluster` to `csv/topic_summary.csv` for `topic_quality_flag`): their row describes a mix of content, not one subject.

**Don't conclude:**
- **Causation.** This is association, not cause: gaming channels may simply have bigger audiences. Channel size and video age are not controlled for.
- **"A row with a big percentage is a big topic."** Percentages hide sample size; always show `video_count`. A row with n=5 can swing wildly.
- **"Rank 1 Shorts equals rank 1 long-form."** Ranks are per format.

---

## 4. Performance-group profiles

**Question:** What makes each performance group different, in plain terms?

**File:** `csv/performance_profiles.csv`. Static versions: `figures/performance_profiles_shorts.png` and `figures/performance_profiles_long_form.png`.

| Role | Column(s) |
|---|---|
| Rows | `performance_rank` + `description` + `video_count` |
| Columns | `z_log_views`, `z_log_likes`, `z_log_comments`, `z_like_rate`, `z_comment_rate`, `z_log_views_per_day` |
| Color | the z value, on a diverging scale centered at 0 (blue = below average, orange = above) |
| Filter | `video_format` |
| Extra context | `median_views_per_day`, `median_like_rate_pct`, `median_comment_rate_pct`, `reach_level`, `engagement_level` |

**How to read it.** Each cell says how far the group's typical video is from the format's average, in standard deviations. +1 is well above average and −1 is well below; ±0.5 is the threshold for "high" or "low" in the descriptions.

Example (tech long-form): rank 4 is "Low reach, high engagement". Its views are low (−1.10), but its comment rate is very high (+3.08). It is a small group of 37 videos with an engaged niche audience.

**Don't conclude:**
- **"`description` is an absolute rating."** It is relative to the format. "High reach" in long-form is lower in raw views per day (median 1,881) than "high reach" in Shorts (median 4,513).
- **"The group is the same as its median."** The z-scores describe the typical video, not every video in the group.

---

## 5. Reach distribution by topic

**Question:** How spread out is reach within each topic, and which topics are reliably high or low?

**File:** `csv/videos.csv`. Summary numbers are in `csv/topic_performance_summary.csv` (median and quartiles). Static version: `figures/reach_by_topic.png`.

| Role | Column(s) |
|---|---|
| Value axis | `views_per_day` on a **log scale** |
| Category axis | `topic_label` (sorted by median) |
| Color / facet | `video_format` |
| Hover | `title`, `channel_name`, `views_per_day` |
| Pre-computed boxes | `median_views_per_day`, `q1_views_per_day`, `q3_views_per_day` (summary file) |

**How to read it.** The box covers the middle half of the topic's videos, and the line is the median. On a log scale, each grid step is ×10.

**Don't conclude:**
- **"Views per day is growth."** It is lifetime average reach (see "Six things not to mix up").
- **"A linear axis works fine."** Reach spans from under 1 to about 8 million views per day, so a linear axis hides almost everything. Keep the log scale.
- **"A few huge videos describe the topic."** Medians are robust; means are pulled by viral outliers, so show medians.

---

## 6. Like-rate distribution by topic

**Question:** Do viewers of some topics react more, per view?

**File:** `csv/videos.csv`, or the quartiles in `csv/topic_performance_summary.csv`. Static version: `figures/like_rate_by_topic.png`.

| Role | Column(s) |
|---|---|
| Value axis | `like_rate_pct` (linear scale, %) |
| Category axis | `topic_label` |
| Color / facet | `video_format` |
| Pre-computed boxes | `median_like_rate_pct`, `q1_like_rate_pct`, `q3_like_rate_pct` |
| Related | `comment_rate_pct` / `median_comment_rate_pct` for comments |

**How to read it.** This is engagement, not reach: likes as a percentage of views. In tech Shorts, hacking/cybersecurity and gaming PCs have the highest median like rates, and AWS/cloud the lowest.

**Don't conclude:**
- **"High like rate means popular."** Small, loyal audiences often have high like rates but low reach.
- **"Like rate measures total engagement."** It excludes comments; show `comment_rate_pct` separately.
- **"Hidden likes are zero."** Videos with hidden likes were excluded, not counted as zero.

---

## 7. Highest-reach comparison

**Question:** Which topics most often produce videos in the highest-reach group, and does it differ between Shorts and long-form?

**File:** `csv/highest_reach_by_topic.csv`. Static version: `figures/highest_reach_by_topic.png`.

| Role | Column(s) |
|---|---|
| Category axis | `topic_label` |
| Bars (grouped) | `shorts_rank1_pct` and `long_form_rank1_pct` |
| Hover / labels | `shorts_rank1_count` / `shorts_total`, `long_form_rank1_count` / `long_form_total` |

**How to read it.** The bar shows the share of a topic's videos (per format) that are in rank 1. In tech: gaming PCs lead in both formats (76% of Shorts, 71% of long-form). Mobile Devices & Gadget Reviews do much better in long-form (43%) than in Shorts (19%).

**Don't conclude:**
- **"A tall bar from a tiny topic is meaningful."** Show the counts alongside the percentages.
- **"An empty value means 0%."** It means the topic has **no videos** in that format, which is different from 0%.

---

## 8. Model evaluation charts (how much to trust the groups)

**Question:** Were the numbers of topics and groups reasonable choices, and are the groups stable?

| Chart | File | Columns |
|---|---|---|
| Choosing the number of topics | `csv/topic_k_evaluation.csv`; `figures/topic_k_evaluation.png` | x = `k`; y = `cosine_silhouette` (higher = better), `davies_bouldin` (lower = better), `inertia` (look for a bend); mark `selected` |
| Choosing the number of performance groups | `csv/performance_k_evaluation.csv`; `figures/performance_k_evaluation_*.png` | same, with `silhouette`, per `video_format`; check `min_cluster_size` |
| Stability | `csv/stability.csv` | `model`, `video_format`, `seed_ari_mean`, `subsample_ari_mean`, `subsample_ari_min` (1 = identical groups every time) |
| What the 3D axes mean | `csv/performance_pca_loadings.csv`, `csv/performance_pca_variance.csv` | heatmap of `feature` × `perf_pc1`..`perf_pc3`; bar of `explained_variance_ratio` |
| How the measurements relate | `csv/feature_correlations.csv`; `figures/feature_correlations.png` | pivot `feature_a` × `feature_b` → `spearman`; filter `video_format` |
| Before/after refactoring | `csv/baseline_comparison.csv` | `comparison`, `adjusted_rand_index` (1.000 = identical to the original research) |

**How to read them (tech cohort).**
- **Topics: 11.** Topic separation is weak at every number tried (silhouette 0.04–0.10), which is normal for short titles. Eleven was chosen after a person reviewed the topics. It is not just the best score: it splits a 34% catch-all into more specific groups.
- **Performance groups: 4**, matching the original research. Three scored slightly higher, but one of its Shorts groups would contain only 2 videos.
- **Stability:**
  - Long-form performance groups are fairly stable (about 0.84 agreement across subsamples).
  - Shorts are less stable (as low as 0.31) because of the 7-video group.
  - Topics come out about 0.68 the same across restarts.
- **Baseline:** the original research results are reproduced exactly (1.000).

**Don't conclude:**
- **"Silhouette proves the groups are real."** It is one signal among several.
- **"Topic boundaries are firm."** Low topic scores mean the boundaries are fuzzy; treat topics as useful groupings, not exact categories.

---

## Topic labels and flagged topics (tech Kaggle 2025 run)

> Other packages: see `COHORT_SUMMARY.md` and `csv/topic_label_review.csv` for that cohort's labels and flags.

All 11 tech topics have **reviewed labels**, approved 2026-11-30 (`topic_label_source` = `manual_review`). The automatic labels are kept for reproducibility in `csv/topic_summary.csv` (`auto_label`) and `csv/topic_label_review.csv`. Labels change names only, never which videos belong to which topic.

| # | Reviewed label (`topic_label`) | Videos | `topic_quality_flag` |
|---|---|---:|---|
| 0 | Ethical Hacking & Cybersecurity | 82 | |
| 1 | AI & AI Agents | 112 | |
| 2 | **Mixed Technical Content** | 162 | `mixed` |
| 3 | Python Programming | 69 | |
| 4 | Software Careers & Tech Industry | 107 | |
| 5 | Gaming PCs & Hardware | 107 | |
| 6 | Mobile Devices & Gadget Reviews | 136 | |
| 7 | **Data Science & Programming (Mixed)** | 70 | `mixed;off_topic_content` |
| 8 | **Multilingual Tech Content** | 70 | `mixed;multilingual` |
| 9 | AWS & Cloud Computing | 62 | |
| 10 | JavaScript & Web Development | 74 | |

**The semantic topics are not all cleanly separated.** Three topics are flagged and should be visibly marked wherever topics appear (an asterisk, a muted color, or a footnote driven by `topic_quality_flag`):

- **Topic 2, Mixed Technical Content.** A catch-all: networking, industrial automation, security labs, coding videos, and unrelated items. It is the least coherent topic: its titles fit other topics about as well as their own. Do not describe it as one subject.
- **Topic 7, Data Science & Programming (Mixed).** Data science, SQL, and Java tutorials, plus off-topic sports videos (see the data-quality note below).
- **Topic 8, Multilingual Tech Content.** Grouped by **language** (Hindi, Portuguese, Spanish, German, Telugu, Indonesian, Filipino), not by subject. The title model is English-focused, so non-English titles land together whatever they are about.

Even the unflagged topics have soft edges: Software Careers and Mobile Devices overlap noticeably with their neighbors. Treat every topic as "mostly about", not "only about".

## Data-quality limitations (tech Kaggle 2025 run)

> Other packages: see `COHORT_SUMMARY.md` and the `quality/` folder (exclusions, channel coverage, feature checks).

- **Off-topic football videos (topic 7).**
  - **What:** 9 long-form videos are Georgia high-school football highlights. They are every video from the channel `channel_name` = "Georgia Web Development" in this dataset.
  - **Why they are there:** they came with the Kaggle tech-channel list. They were kept so the model and its assignments stay reproducible.
  - **Effect:** they do **not** explain topic 7's low reach. They get about 29 views/day versus about 11 for the topic's other videos.
  - **To hide them in a chart:** filter out `channel_name == "Georgia Web Development"`. Say so in the chart note if you do.
- **Six videos excluded** for zero or invalid duration, typically livestream placeholders. All counts are in `run_manifest.json` → `data_quality`.
- **243 videos excluded by date.** They were published before 2024-11-22, outside the original research window.

## Cohort status

| Cohort | Status |
|---|---|
| Tech (`youtube_tech_channels`), Kaggle snapshot 2025-11-20 (`tech_kaggle_2025`), 1,051 videos | **Historical baseline, finalized.** Validated, baseline reproduced, 11 labels approved. |
| Tech, Supabase snapshot 2026-11-30 (`tech_supabase_2026_11`), 2,055 videos | **Current tech run, finalized.** Validated; 10 approved labels (topics 0, 1, and 6 flagged mixed; 3, 4, and 7 channel-dominated). Its topics are not the Kaggle topics. |
| Science/math, filtered (`science_math_filtered_2026_11`), 840 videos from 77 channels | **Primary science/math run, finalized.** Reviewed channel filter, 8 approved labels (topics 2 and 5 flagged mixed). Topic assignments are unstable; treat topics as exploratory. |
| Science/math, unfiltered (`science_math_supabase_2026_11`), 1,825 videos | **Comparison only.** About 39% of its videos are off-topic news; do not use it for science/math conclusions. |
| Gaming, Sports, Food & Cooking (`youtube_general_gaming`, `youtube_general_sports`, `youtube_general_food_cooking`): 7,634 / 2,668 / 1,737 videos selected from the general cohort | **Finalized.** 11 / 6 / 7 approved topic labels (mixed, multilingual, low-coherence and off-topic flags kept) and performance k = 4, each from the cohort's own models. Selection precision: Gaming 92%, Sports 84%, Food 89% (Sports and Food below the 90% target); see each `COHORT_SUMMARY.md`. |
| General (`youtube_general_videos`), Kaggle snapshot 2025-10-21 (`general_kaggle_2025_10_k18`), 124,324 videos | **Finalized.** 18 approved topic labels (flags kept), 8 reviewed genre mappings (`genre_category`), and performance k = 4 on all videos together. The other 71,304 videos are shown as `Mixed / Unclassified`, which is not a genre. Not comparable with the 2026 cohorts. |

To combine cohorts later, stack the per-cohort `videos.csv` files and facet or filter by `cohort`. Compare only columns marked comparable across cohorts in the data dictionary. `topic_label`, ranks, and all PCA coordinates are **not** comparable across cohorts.

## General limitations

- **Association only.** Channel audience size is not controlled for.
- **Age effect on performance.** `views_per_day` is a lifetime average, so it depends on video age:
  - In tech, older videos have lower views per day (rank correlation −0.44).
  - In filtered science/math, the "engaged niche" groups are much older (about 150 days) than the others (about 30–50 days).
  - Check the age table in `COHORT_SUMMARY.md` before calling one rank "better".
- **"Shorts" = duration under 180 seconds,** not YouTube's official Shorts flag (the API does not expose it). In science/math most "Shorts" are short regular uploads (median about 104 s), because the collector skipped real Shorts.
- **Topic instability.** Filtered science/math topics agree only about 0.44 across re-runs, so many videos sit between neighboring topics. Show topics as exploratory groupings, and mark mixed topics (`topic_quality_flag`).
- **Small groups.** Several Shorts topic groups have fewer than 10 videos (marked `*`); don't headline their percentages.
- **English-focused title model.** Non-English titles may cluster by language.
- **Genres vs. topics (general cohort).** `topic_label` is a semantic cluster. `genre_category` is a reviewed grouping of whole topics. `Mixed / Unclassified` collects mixed, language-dominated, and format-dominated topics; do not chart it as if it were a genre with a single meaning. Use `genre_category_type` and `genre_confidence` to qualify genre views.
- **Subject cohorts (Gaming, Sports, Food & Cooking).** Each is a reviewed selection with measured precision and recall (see `COHORT_SUMMARY.md`). Recall is low, so shares describe the selected videos, not every video on the subject. Ranks come from each cohort's own model; do not compare them across subjects or with the general model.
- **General cohort data.** The cohort is a single 2025 Kaggle snapshot with an unverified license. Duration is almost always missing, so there is no Shorts / long-form split. Do not compare it with the 2026 tech and science/math cohorts.
- **Selected cohorts.** The tech and science/math cohorts are each a chosen list of about 130 channels; the general cohort has about 10 recent videos per channel. None is a sample of all of YouTube. Science/math is shown after a reviewed channel filter; see the unfiltered comparison package for what was removed.
