"""Run configuration: every dataset-specific choice lives in a JSON file, not in code."""

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class InputConfig:
    # "video_csv": one row per video observation (e.g. the Kaggle tech file).
    # "supabase_export": a folder of the six exported Supabase tables.
    kind: str
    path: str
    # Column renames applied to a video CSV before validation (source name -> schema name).
    column_map: dict = field(default_factory=dict)
    # Supabase export only: restrict to one cohort and, optionally, to snapshots up to a date.
    cohort_name: Optional[str] = None
    snapshot_sources: Optional[list] = None
    as_of_date: Optional[str] = None
    # Exact collection date to use (one consistent observation day for every video).
    snapshot_date: Optional[str] = None
    # Reviewed channel classification (channel_id, decision include/exclude, ...); see
    # modeling/configs/channel_filters/. Channels marked exclude are left out of the analysis.
    channel_filter_path: Optional[str] = None
    # Reviewed video-level selection (CSV with a video_id column), e.g. a subject cohort written by
    # `python -m modeling.subject_select`. Only listed videos are analysed; every listed id must be loaded.
    video_filter_path: Optional[str] = None
    # SHA-256 of that file as frozen (modeling/configs/subjects/selection_lock.json); loading fails if it differs.
    video_filter_sha256: Optional[str] = None
    # SMOKE TESTS ONLY: keep a fixed random sample of this many loaded videos (never set for real runs).
    max_videos: Optional[int] = None


@dataclass
class FilterConfig:
    published_start: Optional[str] = None
    published_end: Optional[str] = None
    # Observation-anchored window: keep videos at least min_age_days and at most max_age_days old
    # at their own observation time (works for any snapshot date, unlike fixed calendar dates).
    min_age_days: Optional[float] = None
    max_age_days: Optional[float] = None
    shorts_max_seconds: float = 180.0
    # False = no Shorts/long-form split; every video is in the single format "All videos".
    split_formats: bool = True
    # False = keep videos without a usable duration (only valid when split_formats is False).
    require_duration: bool = True


@dataclass
class TopicConfig:
    model_name: str = "all-MiniLM-L6-v2"
    # Integer for a fixed k, or "auto" to choose from k_candidates by cosine silhouette.
    k: Union[int, str] = "auto"
    k_candidates: list = field(default_factory=lambda: list(range(4, 13)))
    # Always evaluated and reported, even when "auto" chooses something else.
    reference_k: Optional[int] = 8
    min_cluster_size: int = 15
    n_representative_titles: int = 6
    n_terms: int = 8
    # Optional CSV of manually reviewed labels (see MODELING.md).
    manual_labels_path: Optional[str] = None
    # Optional reviewed topic -> genre mapping (fingerprint, topic_cluster, grouping_type, proposed_genre,
    # genre_confidence). Applied with modeling.relabel; unmapped topics become "Mixed / Unclassified".
    genre_mapping_path: Optional[str] = None
    # Compute silhouette / per-topic coherence on a random sample of this many videos (None = all).
    silhouette_sample_size: Optional[int] = None


@dataclass
class PerformanceConfig:
    k: int = 4
    k_candidates: list = field(default_factory=lambda: list(range(2, 9)))
    n_components: int = 3
    min_videos: int = 30
    # Features the model is fit on (None = the original six). Profiles still describe all six.
    features: Optional[list] = None
    silhouette_sample_size: Optional[int] = None


@dataclass
class StabilityConfig:
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    n_subsamples: int = 10
    subsample_fraction: float = 0.8


@dataclass
class BaselineConfig:
    # Reproduce the original experimental model on the same input, then compare.
    enabled: bool = False
    topic_k: int = 8
    performance_k: int = 4
    performance_published_start: Optional[str] = None
    performance_published_end: Optional[str] = None
    # Optional original experimental export with video_id + cluster columns, for agreement checks.
    reference_assignments_path: Optional[str] = None


@dataclass
class RunConfig:
    run_name: str
    cohort_label: str
    input: InputConfig
    output_dir: str = "data/processed/modeling"
    cache_dir: str = "data/interim/modeling"
    random_state: int = 42
    # Cap on points drawn in scatter figures (semantic map, 3D PNG and HTML); larger runs are
    # stratified-sampled for drawing only. None = draw every video.
    max_plot_points: Optional[int] = None
    filters: FilterConfig = field(default_factory=FilterConfig)
    topics: TopicConfig = field(default_factory=TopicConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    stability: StabilityConfig = field(default_factory=StabilityConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)

    def resolve(self, path: Optional[str]) -> Optional[Path]:
        """Resolve a configured path relative to the repository root."""
        if path is None:
            return None
        p = Path(path)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def run_dir(self) -> Path:
        return self.resolve(self.output_dir) / self.run_name

    def to_dict(self) -> dict:
        return asdict(self)


_SECTIONS = {
    "input": InputConfig, "filters": FilterConfig, "topics": TopicConfig,
    "performance": PerformanceConfig, "stability": StabilityConfig, "baseline": BaselineConfig,
}


def from_dict(data: dict) -> RunConfig:
    data = dict(data)
    for key, cls in _SECTIONS.items():
        if key in data:
            data[key] = cls(**data[key])
    config = RunConfig(**data)
    k = config.topics.k
    if not (k == "auto" or (isinstance(k, int) and k >= 2)):
        raise ValueError('topics.k must be "auto" or an integer >= 2')
    if not config.filters.require_duration and config.filters.split_formats:
        raise ValueError("filters.require_duration=false needs filters.split_formats=false (no duration, no split)")
    if config.performance.features is not None:
        from .features import PERFORMANCE_FEATURES
        unknown = set(config.performance.features) - set(PERFORMANCE_FEATURES)
        if unknown or len(config.performance.features) < 2:
            raise ValueError(f"performance.features must be >=2 of {PERFORMANCE_FEATURES}; got {config.performance.features}")
    if config.input.kind not in ("video_csv", "supabase_export"):
        raise ValueError("input.kind must be 'video_csv' or 'supabase_export'")
    return config


def load_config(path) -> RunConfig:
    with open(path, encoding="utf-8") as stream:
        return from_dict(json.load(stream))
