"""Single source of truth for every dashboard export: column order, meaning, type, units,
nullability, and comparability. No third-party imports, so any tool can read it.

    python -m modeling.schema      # regenerate modeling/DATA_DICTIONARY.md from this file

The pipeline writes these exact columns, the validator checks them, and the tests check that
the data dictionary and the visualization starter only use columns defined here.
"""

from pathlib import Path

# Each column: (name, type, units, nullable, comparable across cohorts, comparable across formats, meaning)
# Comparability: "yes" = same scale everywhere; "no" = only meaningful inside one run/cohort or format.
C = tuple

EXPORTS = {
    "videos.csv": ("One row per video. The main table for scatterplots, distributions, filters, and tooltips.", [
        C(("cohort", "string", "-", "no", "yes", "yes", "Cohort name from the run configuration, e.g. `youtube_tech_channels`.")),
        C(("video_id", "string", "-", "no", "yes", "yes", "YouTube video ID. Unique within a file; the key that joins every table.")),
        C(("channel_id", "string", "-", "no", "yes", "yes", "YouTube channel ID.")),
        C(("channel_name", "string", "-", "no", "yes", "yes", "Channel display name.")),
        C(("title", "string", "-", "no", "yes", "yes", "Video title as observed.")),
        C(("published_at", "datetime", "ISO 8601, UTC", "no", "yes", "yes", "When the video was published.")),
        C(("observed_at", "datetime", "ISO 8601, UTC", "no", "yes", "yes", "When the counts were measured. Tech 2025 run: 2025-11-20 for every video.")),
        C(("duration_sec", "float", "seconds", "yes", "yes", "yes", "Video length. Empty when the source has no duration (general cohort).")),
        C(("video_format", "string", "`Shorts` / `Long-form` / `All videos`", "no", "yes", "yes", "`Shorts` if shorter than 180 seconds (configurable), otherwise `Long-form`. Based on length, not YouTube's own label. `All videos` when a cohort is not split by duration (e.g. the general cohort, where duration is mostly missing).")),
        C(("view_count", "integer", "views", "no", "yes", "yes", "Total views at `observed_at` (lifetime, cumulative).")),
        C(("like_count", "integer", "likes", "no", "yes", "yes", "Total likes at `observed_at`.")),
        C(("comment_count", "integer", "comments", "no", "yes", "yes", "Total comments at `observed_at`.")),
        C(("age_days", "float", "days", "no", "yes", "yes", "`observed_at - published_at`, minimum 1 day.")),
        C(("views_per_day", "float", "views/day", "no", "yes", "yes", "`view_count / age_days`: average views per day over the video's whole life. Not current growth.")),
        C(("like_rate_pct", "float", "% of views", "no", "yes", "yes", "Likes as a percentage of views (capped at 100%).")),
        C(("comment_rate_pct", "float", "% of views", "no", "yes", "yes", "Comments as a percentage of views (capped at 100%).")),
        C(("log_views", "float", "log(1 + views)", "no", "yes", "yes", "Model feature: log-transformed views.")),
        C(("log_likes", "float", "log(1 + likes)", "no", "yes", "yes", "Model feature: log-transformed likes.")),
        C(("log_comments", "float", "log(1 + comments)", "no", "yes", "yes", "Model feature: log-transformed comments.")),
        C(("like_rate", "float", "fraction 0-1", "no", "yes", "yes", "Model feature: likes / views (same as `like_rate_pct` / 100).")),
        C(("comment_rate", "float", "fraction 0-1", "no", "yes", "yes", "Model feature: comments / views.")),
        C(("log_views_per_day", "float", "log(1 + views/day)", "no", "yes", "yes", "Model feature: log-transformed views per day. Good for color or size scales.")),
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Semantic topic ID from title meaning. Arbitrary number; only meaningful inside this run. Shared by both formats.")),
        C(("topic_label", "string", "-", "no", "no", "yes", "Display name of the topic: reviewed label if approved, otherwise the automatic label.")),
        C(("topic_label_source", "string", "`automatic` / `manual_review`", "no", "yes", "yes", "Whether `topic_label` was reviewed by a person.")),
        C(("topic_quality_flag", "string", "`;`-separated: `mixed`, `multilingual`, `off_topic_content`", "yes", "yes", "yes", "Reviewer caveat for the topic. Empty = no caveat. Mark flagged topics in the dashboard (e.g. an asterisk or a note); they are not cleanly separated subjects.")),
        C(("performance_cluster", "integer", "ID", "yes", "no", "no", "Performance group ID from the K-means model. Arbitrary number; fit separately per format. Empty if the format was too small to model.")),
        C(("performance_rank", "integer", "1 = highest reach", "yes", "no", "no", "Performance group ordered by median views per day within the format (1 = highest). Relative: rank 1 Shorts and rank 1 long-form are not the same level. Empty if not modeled.")),
        C(("performance_description", "string", "-", "yes", "no", "no", "Plain-language profile of the performance group, e.g. `High reach, average engagement (...)`, measured relative to the format.")),
        C(("perf_pc1", "float", "standardized units", "yes", "no", "no", "1st principal component of the six performance features: the space the performance model clustered in. Use for the 3D plot.")),
        C(("perf_pc2", "float", "standardized units", "yes", "no", "no", "2nd performance component (see `performance_pca_loadings.csv`).")),
        C(("perf_pc3", "float", "standardized units", "yes", "no", "no", "3rd performance component.")),
        C(("semantic_viz_x", "float", "unitless", "no", "no", "yes", "Horizontal position on the semantic map (2D projection of title meaning). Visualization only; never used for clustering.")),
        C(("semantic_viz_y", "float", "unitless", "no", "no", "yes", "Vertical position on the semantic map.")),
        C(("outlier_feature_count", "integer", "0-6", "no", "no", "yes", "On how many of the six features the video is an extreme value within its cohort (flag only; nothing removed).")),        C(("genre_category", "string", "-", "yes", "no", "yes", "Optional. Reviewed broad genre for the video's topic, or `Mixed / Unclassified` when the topic is mixed, language-dominated, or format-dominated (those videos do not form one genre).")),
        C(("genre_category_type", "string", "`clear genre` / `mixed` / `language-dominated` / `format-dominated`", "yes", "no", "yes", "Optional. What kind of grouping the topic is: a subject genre, or grouped mainly by language or title format.")),
        C(("genre_confidence", "string", "`high` / `medium` / `none`", "yes", "no", "yes", "Optional. Reviewer confidence in the genre mapping (`none` for unmapped topics).")),
    ]),
    "topic_summary.csv": ("One row per semantic topic: labels and what is inside the topic.", [
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Topic ID (joins to `videos.csv`).")),
        C(("video_count", "integer", "videos", "no", "yes", "yes", "Videos in the topic (both formats).")),
        C(("auto_label", "string", "-", "no", "no", "yes", "Automatic label: the topic's three most distinctive title terms.")),
        C(("top_terms", "string", "comma-separated", "no", "no", "yes", "Up to eight distinctive title terms.")),
        C(("representative_titles", "string", "`||`-separated", "no", "no", "yes", "Titles closest to the topic's center (most typical).")),
        C(("channel_count", "integer", "channels", "no", "yes", "yes", "Distinct channels in the topic.")),
        C(("top_channel", "string", "-", "no", "yes", "yes", "Channel with the most videos in the topic.")),
        C(("top_channel_share", "float", "fraction 0-1", "no", "yes", "yes", "Share of the topic's videos from `top_channel`; high values mean one channel dominates.")),
        C(("mean_silhouette", "float", "-1 to 1", "no", "no", "yes", "How tightly the topic's titles group together (cosine silhouette). Higher = more coherent; near 0 or below = mixed.")),
        C(("manual_label", "string", "-", "yes", "no", "yes", "Approved reviewed label, if any.")),
        C(("topic_label", "string", "-", "no", "no", "yes", "Display label (manual if approved, otherwise automatic).")),
        C(("label_source", "string", "`automatic` / `manual_review`", "no", "yes", "yes", "Where `topic_label` came from.")),
        C(("topic_quality_flag", "string", "`;`-separated: `mixed`, `multilingual`, `off_topic_content`", "yes", "yes", "yes", "Reviewer caveat for the topic (empty = none).")),
        C(("median_views_per_day", "float", "views/day", "no", "yes", "yes", "Median views per day of the topic's videos (both formats).")),
        C(("median_like_rate_pct", "float", "% of views", "no", "yes", "yes", "Median like rate of the topic's videos.")),
        C(("shorts_share", "float", "fraction 0-1", "no", "yes", "yes", "Share of the topic's videos that are Shorts.")),        C(("genre_category", "string", "-", "yes", "no", "yes", "Optional. Reviewed broad genre for the video's topic, or `Mixed / Unclassified` when the topic is mixed, language-dominated, or format-dominated (those videos do not form one genre).")),
        C(("genre_category_type", "string", "`clear genre` / `mixed` / `language-dominated` / `format-dominated`", "yes", "no", "yes", "Optional. What kind of grouping the topic is: a subject genre, or grouped mainly by language or title format.")),
        C(("genre_confidence", "string", "`high` / `medium` / `none`", "yes", "no", "yes", "Optional. Reviewer confidence in the genre mapping (`none` for unmapped topics).")),
    ]),
    "topic_performance_matrix.csv": ("Topic x performance rank, per format. One row per cell, including empty cells.", [
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Topic ID.")),
        C(("topic_label", "string", "-", "no", "no", "yes", "Topic display label.")),
        C(("performance_rank", "integer", "1 = highest reach", "no", "no", "no", "Performance rank within the format.")),
        C(("video_format", "string", "`Shorts` / `Long-form`", "no", "yes", "yes", "Format this cell belongs to.")),
        C(("video_count", "integer", "videos", "no", "yes", "no", "Videos of this topic, format, and rank.")),
        C(("topic_total_videos", "integer", "videos", "no", "yes", "no", "Videos of this topic in this format (row total).")),
        C(("pct_within_topic", "float", "%", "no", "no", "no", "`video_count / topic_total_videos * 100`. Each topic's row sums to 100 within a format.")),
    ]),
    "topic_performance_summary.csv": ("Continuous performance by format and topic (medians and quartiles).", [
        C(("video_format", "string", "`Shorts` / `Long-form`", "no", "yes", "yes", "Format.")),
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Topic ID.")),
        C(("topic_label", "string", "-", "no", "no", "yes", "Topic display label.")),
        C(("video_count", "integer", "videos", "no", "yes", "yes", "Videos in this format and topic.")),
        C(("channel_count", "integer", "channels", "no", "yes", "yes", "Distinct channels.")),
        C(("median_views", "float", "views", "no", "yes", "yes", "Median total views.")),
        C(("median_views_per_day", "float", "views/day", "no", "yes", "yes", "Median views per day.")),
        C(("q1_views_per_day", "float", "views/day", "no", "yes", "yes", "25th percentile of views per day.")),
        C(("q3_views_per_day", "float", "views/day", "no", "yes", "yes", "75th percentile of views per day.")),
        C(("median_like_rate_pct", "float", "% of views", "no", "yes", "yes", "Median like rate.")),
        C(("q1_like_rate_pct", "float", "% of views", "no", "yes", "yes", "25th percentile of like rate.")),
        C(("q3_like_rate_pct", "float", "% of views", "no", "yes", "yes", "75th percentile of like rate.")),
        C(("median_comment_rate_pct", "float", "% of views", "no", "yes", "yes", "Median comment rate.")),
    ]),
    "highest_reach_by_topic.csv": ("One row per topic: how much of it lands in performance rank 1, per format.", [
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Topic ID.")),
        C(("topic_label", "string", "-", "no", "no", "yes", "Topic display label.")),
        C(("long_form_total", "float", "videos", "yes", "yes", "no", "Long-form videos in the topic (empty if none or long-form not modeled).")),
        C(("shorts_total", "float", "videos", "yes", "yes", "no", "Shorts in the topic (empty if none or Shorts not modeled).")),
        C(("long_form_rank1_count", "float", "videos", "yes", "yes", "no", "Long-form videos in rank 1.")),
        C(("shorts_rank1_count", "float", "videos", "yes", "yes", "no", "Shorts in rank 1.")),
        C(("long_form_rank1_pct", "float", "%", "yes", "no", "no", "Share of the topic's long-form videos in rank 1.")),
        C(("shorts_rank1_pct", "float", "%", "yes", "no", "no", "Share of the topic's Shorts in rank 1.")),
        C(("all_videos_total", "float", "videos", "yes", "yes", "no", "Videos in the topic, for cohorts not split by format (optional column).")),
        C(("all_videos_rank1_count", "float", "videos", "yes", "yes", "no", "Videos of the topic in rank 1, for unsplit cohorts (optional column).")),
        C(("all_videos_rank1_pct", "float", "%", "yes", "no", "no", "Share of the topic in rank 1, for unsplit cohorts (optional column).")),
    ]),
    "genre_summary.csv": ("Optional. One row per reviewed genre category (plus `Mixed / Unclassified`): size and performance mix.", [
        C(("genre_category", "string", "-", "no", "no", "yes", "Genre, or `Mixed / Unclassified` (not a genre: mixed, language-, and format-dominated topics together).")),
        C(("genre_category_type", "string", "-", "no", "no", "yes", "`clear genre`, or `unclassified` for the Mixed / Unclassified row.")),
        C(("genre_confidence", "string", "`high` / `medium` / `none`", "no", "no", "yes", "Lowest reviewer confidence among the genre's topics.")),
        C(("topic_count", "integer", "topics", "no", "no", "yes", "Topics mapped to this row.")),
        C(("video_count", "integer", "videos", "no", "yes", "yes", "Videos.")),
        C(("share_of_videos", "float", "fraction 0-1", "no", "no", "yes", "Share of the cohort's modeled videos.")),
        C(("median_views_per_day", "float", "views/day", "no", "yes", "yes", "Median views per day.")),
        C(("median_like_rate_pct", "float", "% of views", "no", "yes", "yes", "Median like rate.")),
        C(("rank1_share", "float", "fraction 0-1", "yes", "no", "no", "Share of the row's videos in performance rank 1 (highest reach).")),
    ]),
    "comment_quality_by_topic.csv": ("Optional. Comments checked separately from the model: disabled comments may be stored as zero.", [
        C(("video_format", "string", "`Shorts` / `Long-form` / `All videos`", "no", "yes", "yes", "Format.")),
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Topic ID.")),
        C(("topic_label", "string", "-", "no", "no", "yes", "Topic display label.")),
        C(("video_count", "integer", "videos", "no", "yes", "yes", "Videos in this format and topic.")),
        C(("zero_comment_share", "float", "fraction 0-1", "no", "no", "yes", "Share of videos with zero comments. High values (e.g. children's content) usually mean comments were disabled, not that viewers didn't comment.")),
        C(("zero_like_share", "float", "fraction 0-1", "no", "no", "yes", "Share of videos with zero likes (may include hidden likes).")),
        C(("median_comment_rate_pct", "float", "% of views", "no", "no", "yes", "Median comment rate; unreliable where zero_comment_share is high.")),
        C(("median_like_rate_pct", "float", "% of views", "no", "yes", "yes", "Median like rate.")),
    ]),
    "performance_profiles.csv": ("One row per performance group: size, medians, and how it differs from its format overall.", [
        C(("performance_cluster", "integer", "ID", "no", "no", "no", "Performance group ID (joins to `videos.csv` with `video_format`).")),
        C(("performance_rank", "integer", "1 = highest reach", "no", "no", "no", "Rank by median views per day within the format.")),
        C(("video_count", "integer", "videos", "no", "yes", "no", "Videos in the group.")),
        C(("share_of_videos", "float", "fraction 0-1", "no", "yes", "no", "Share of the format's modeled videos.")),
        C(("median_views", "float", "views", "no", "yes", "yes", "Median total views.")),
        C(("median_views_per_day", "float", "views/day", "no", "yes", "yes", "Median views per day.")),
        C(("median_like_rate_pct", "float", "% of views", "no", "yes", "yes", "Median like rate.")),
        C(("median_comment_rate_pct", "float", "% of views", "no", "yes", "yes", "Median comment rate.")),
        C(("reach_level", "string", "`high` / `average` / `low`", "no", "no", "no", "Reach relative to the format (average z-score of views and views per day; >= +0.5 high, <= -0.5 low).")),
        C(("engagement_level", "string", "`high` / `average` / `low`", "no", "no", "no", "Engagement relative to the format (average z-score of like rate and comment rate).")),
        C(("description", "string", "-", "no", "no", "no", "Plain-language profile built from the measured values.")),
        C(("z_log_views", "float", "standard deviations", "no", "no", "no", "Group median minus format mean, in standard deviations: views.")),
        C(("z_log_likes", "float", "standard deviations", "no", "no", "no", "Same, for likes.")),
        C(("z_log_comments", "float", "standard deviations", "no", "no", "no", "Same, for comments.")),
        C(("z_like_rate", "float", "standard deviations", "no", "no", "no", "Same, for like rate.")),
        C(("z_comment_rate", "float", "standard deviations", "no", "no", "no", "Same, for comment rate.")),
        C(("z_log_views_per_day", "float", "standard deviations", "no", "no", "no", "Same, for views per day.")),
        C(("video_format", "string", "`Shorts` / `Long-form`", "no", "yes", "yes", "Format the group belongs to.")),
    ]),
    "performance_pca_loadings.csv": ("What each 3D axis means: weight of each feature on each performance component.", [
        C(("feature", "string", "-", "no", "yes", "yes", "One of the six model features.")),
        C(("perf_pc1", "float", "weight -1 to 1", "no", "no", "no", "Feature's weight on component 1 (large absolute value = drives this axis).")),
        C(("perf_pc2", "float", "weight -1 to 1", "no", "no", "no", "Weight on component 2.")),
        C(("perf_pc3", "float", "weight -1 to 1", "no", "no", "no", "Weight on component 3.")),
        C(("video_format", "string", "`Shorts` / `Long-form`", "no", "yes", "yes", "Format the components were fit on.")),
    ]),
    "performance_pca_variance.csv": ("How much information the three performance components keep.", [
        C(("video_format", "string", "`Shorts` / `Long-form`", "no", "yes", "yes", "Format.")),
        C(("component", "string", "`perf_pc1`..`perf_pc3`", "no", "yes", "yes", "Component name.")),
        C(("explained_variance_ratio", "float", "fraction 0-1", "no", "no", "no", "Share of the six features' variance this component keeps.")),
        C(("cumulative", "float", "fraction 0-1", "no", "no", "no", "Running total.")),
    ]),
    "topic_k_evaluation.csv": ("Model check: quality scores for each candidate number of topics.", [
        C(("k", "integer", "topics", "no", "yes", "yes", "Number of topics tried.")),
        C(("cosine_silhouette", "float", "-1 to 1", "no", "no", "yes", "Separation of topics; higher is better. Text topics usually score low (< 0.2).")),
        C(("davies_bouldin", "float", ">= 0", "no", "no", "yes", "Overlap between topics; lower is better.")),
        C(("inertia", "float", "-", "no", "no", "yes", "Within-topic spread; always falls as k grows (look for an elbow).")),
        C(("min_cluster_size", "integer", "videos", "no", "no", "yes", "Smallest topic at this k.")),
        C(("max_cluster_size", "integer", "videos", "no", "no", "yes", "Largest topic at this k.")),
        C(("cluster_sizes", "string", "space-separated", "no", "no", "yes", "All topic sizes, largest first.")),
        C(("selected", "boolean", "-", "no", "yes", "yes", "True for the k used in this run.")),
    ]),
    "performance_k_evaluation.csv": ("Model check: quality scores for each candidate number of performance groups, per format.", [
        C(("k", "integer", "groups", "no", "yes", "yes", "Number of groups tried.")),
        C(("silhouette", "float", "-1 to 1", "no", "no", "no", "Separation of groups; higher is better.")),
        C(("davies_bouldin", "float", ">= 0", "no", "no", "no", "Overlap between groups; lower is better.")),
        C(("inertia", "float", "-", "no", "no", "no", "Within-group spread.")),
        C(("min_cluster_size", "integer", "videos", "no", "no", "no", "Smallest group (a tiny group makes a high score misleading).")),
        C(("max_cluster_size", "integer", "videos", "no", "no", "no", "Largest group.")),
        C(("cluster_sizes", "string", "space-separated", "no", "no", "no", "All group sizes, largest first.")),
        C(("video_format", "string", "`Shorts` / `Long-form`", "no", "yes", "yes", "Format.")),
        C(("selected", "boolean", "-", "no", "yes", "yes", "True for the k used in this run.")),
    ]),
    "stability.csv": ("Model check: do the groups come out the same when the model is re-run?", [
        C(("model", "string", "`topics` / `performance`", "no", "yes", "yes", "Which model.")),
        C(("video_format", "string", "`All` / `Shorts` / `Long-form`", "no", "yes", "yes", "Format (`All` for topics).")),
        C(("k", "integer", "groups", "no", "yes", "yes", "Number of groups.")),
        C(("seed_ari_mean", "float", "0-1", "no", "no", "no", "Agreement across random restarts (1 = identical).")),
        C(("seed_ari_min", "float", "0-1", "no", "no", "no", "Worst agreement across restarts.")),
        C(("subsample_ari_mean", "float", "0-1", "no", "no", "no", "Agreement when refit on random 80% samples.")),
        C(("subsample_ari_min", "float", "0-1", "no", "no", "no", "Worst subsample agreement.")),
    ]),
    "feature_correlations.csv": ("How the six performance features move together.", [
        C(("feature_a", "string", "-", "no", "yes", "yes", "First feature.")),
        C(("feature_b", "string", "-", "no", "yes", "yes", "Second feature.")),
        C(("spearman", "float", "-1 to 1", "no", "no", "no", "Rank correlation (1 = always rise together, -1 = opposite).")),
        C(("video_format", "string", "`All` / `Shorts` / `Long-form`", "no", "yes", "yes", "Which videos were used.")),
    ]),
    "baseline_comparison.csv": ("Before/after check against the original experimental model.", [
        C(("comparison", "string", "-", "no", "yes", "yes", "What is compared.")),
        C(("matched_videos", "integer", "videos", "no", "yes", "yes", "Videos matched by `video_id`.")),
        C(("adjusted_rand_index", "float", "about 0-1", "no", "no", "no", "Agreement of the two groupings (1 = identical, 0 = chance).")),
    ]),
    "topic_label_review.csv": ("Label review sheet: one row per topic, with recommended labels awaiting approval.", [
        C(("fingerprint", "string", "-", "no", "no", "no", "Identifies the exact topic model; labels only apply to a matching run.")),
        C(("topic_cluster", "integer", "ID", "no", "no", "yes", "Topic ID.")),
        C(("video_count", "integer", "videos", "no", "yes", "yes", "Videos in the topic.")),
        C(("auto_label", "string", "-", "no", "no", "yes", "Current automatic label.")),
        C(("recommended_label", "string", "-", "yes", "no", "yes", "Proposed descriptive label (not applied until approved).")),
        C(("review_status", "string", "`awaiting_approval` / `approved` / `no_proposal`", "no", "yes", "yes", "Approval state of the recommended label.")),
        C(("flags", "string", "`;`-separated", "yes", "yes", "yes", "`ambiguous`, `mixed`, `multilingual`, `off_topic_content`, `channel_dominated`, `low_coherence` (negative coherence: titles fit other topics as well as their own), when they apply.")),
        C(("rationale", "string", "-", "yes", "no", "yes", "Why the label is recommended and what the flags mean here.")),
        C(("top_terms", "string", "comma-separated", "no", "no", "yes", "Distinctive title terms.")),
        C(("representative_title_1", "string", "-", "yes", "no", "yes", "Most typical title.")),
        C(("representative_title_2", "string", "-", "yes", "no", "yes", "2nd most typical title.")),
        C(("representative_title_3", "string", "-", "yes", "no", "yes", "3rd most typical title.")),
        C(("representative_title_4", "string", "-", "yes", "no", "yes", "4th most typical title.")),
        C(("representative_title_5", "string", "-", "yes", "no", "yes", "5th most typical title.")),
        C(("mean_silhouette", "float", "-1 to 1", "no", "no", "yes", "Topic coherence (see `topic_summary.csv`).")),
        C(("likely_non_english_share", "float", "fraction 0-1", "no", "yes", "yes", "Share of titles that look non-English (heuristic: non-Latin script, accented letters, or common non-English words).")),
        C(("top_channel", "string", "-", "no", "yes", "yes", "Most frequent channel.")),
        C(("top_channel_share", "float", "fraction 0-1", "no", "yes", "yes", "Its share of the topic.")),
        C(("median_views_per_day", "float", "views/day", "no", "yes", "yes", "Median views per day.")),
    ]),
}


# Exports and columns that only some runs produce (absent from older runs, which still validate).
OPTIONAL_EXPORTS = {"comment_quality_by_topic.csv", "genre_summary.csv"}
OPTIONAL_COLUMNS = {"all_videos_total", "all_videos_rank1_count", "all_videos_rank1_pct",
                    "genre_category", "genre_category_type", "genre_confidence"}


def columns(name):
    return [c[0] for c in EXPORTS[name][1]]


VIDEO_COLUMNS = columns("videos.csv")
# Files every pipeline run must produce (the label review is produced separately).
PIPELINE_EXPORTS = [n for n in EXPORTS if n != "topic_label_review.csv"]


def data_dictionary_markdown() -> str:
    lines = [
        "# Data dictionary: CreatorLens modeling exports",
        "",
        "<!-- Generated by `python -m modeling.schema` from modeling/schema.py. Do not edit by hand. -->",
        "",
        "Every column in every dashboard CSV.",
        "",
        "- **Null?** says whether a cell can be empty.",
        "- **Cohorts?** says whether a value can be compared between cohorts (e.g. tech vs. science/math).",
        "- **Formats?** says whether it can be compared between Shorts and long-form.",
        "",
        "\"no\" means the value is relative to its own run, cohort, or format, so compare it only inside one.",
        "",
        "Datetimes are ISO 8601 strings in UTC. Integer columns that can be empty may load as floats in pandas.",
        "",
    ]
    for name, (purpose, cols) in EXPORTS.items():
        lines += [f"## `{name}`", "", purpose, "",
                  "| Column | Meaning | Type | Units | Null? | Cohorts? | Formats? |",
                  "|---|---|---|---|---|---|---|"]
        for col, dtype, units, nullable, cohorts, formats, meaning in cols:
            lines.append(f"| `{col}` | {meaning} | {dtype} | {units} | {nullable} | {cohorts} | {formats} |")
        lines.append("")
    return "\n".join(lines)


DICTIONARY_PATH = Path(__file__).resolve().parent / "DATA_DICTIONARY.md"

if __name__ == "__main__":
    DICTIONARY_PATH.write_text(data_dictionary_markdown(), encoding="utf-8")
    print(f"wrote {DICTIONARY_PATH}")
