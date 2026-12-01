"""Compare topic clusterings at two (or more) k values on the same cohort, for human review.

    python -m modeling.compare_topic_k --config modeling/configs/tech_kaggle_2025.json --k 8 11

Uses the same cleaned videos, cached embeddings, and seed as the main run. It does not change
the configured k; it writes evidence for choosing one to <run_dir>/topic_k_comparison/:
- topics_k<k>.csv: size, automatic label, terms, representative titles, channel concentration,
  median views per day and like rate, per cluster;
- crosswalk_k<a>_k<b>.csv: how many videos of each k=a cluster land in each k=b cluster;
- splits_k<a>_k<b>.csv: for each k=a cluster, which k=b clusters it divides into.
"""

import argparse

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import topics
from .config import load_config
from .dataset import clean, load_input
from .features import add_features


def cluster_table(df, X, k, config):
    labels, centers = topics.fit(X, k, config.random_state)
    summary = topics.describe(df, X, labels, centers, config.topics.n_representative_titles, config.topics.n_terms)
    perf = (df.assign(topic_cluster=labels).groupby("topic_cluster")
            .agg(median_views_per_day=("views_per_day", "median"),
                 median_like_rate_pct=("like_rate", lambda s: 100 * s.median())))
    return labels, summary.merge(perf, on="topic_cluster")


def compare(config, ks, embed_fn=None):
    df, _ = clean(load_input(config), config.filters.published_start, config.filters.published_end)
    df = add_features(df, config.filters.shorts_max_seconds)
    if embed_fn is None:
        cache = config.resolve(config.cache_dir)
        embed_fn = lambda titles: topics.embed(titles, config.topics.model_name, cache)
    X = embed_fn(df["title"].tolist())
    out = config.run_dir / "topic_k_comparison"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in ks:
        labels, summary = cluster_table(df, X, k, config)
        summary.to_csv(out / f"topics_k{k}.csv", index=False)
        results[k] = (labels, summary)

    lines = []
    for a, b in zip(ks, ks[1:]):
        (la, sa), (lb, sb) = results[a], results[b]
        name_a = dict(zip(sa["topic_cluster"], sa["auto_label"]))
        name_b = dict(zip(sb["topic_cluster"], sb["auto_label"]))
        cross = pd.crosstab(pd.Series(la, name=f"k{a}_cluster"), pd.Series(lb, name=f"k{b}_cluster"))
        long = cross.stack().rename("videos").reset_index()
        long = long[long["videos"] > 0]
        long[f"k{a}_label"] = long[f"k{a}_cluster"].map(name_a)
        long[f"k{b}_label"] = long[f"k{b}_cluster"].map(name_b)
        long["share_of_k%d_cluster" % a] = (long["videos"] /
                                           long.groupby(f"k{a}_cluster")["videos"].transform("sum")).round(3)
        long.to_csv(out / f"crosswalk_k{a}_k{b}.csv", index=False)
        # A k=a cluster "splits" when at least two k=b clusters each take >= 20% of it.
        splits = []
        for ca, group in long.groupby(f"k{a}_cluster"):
            major = group[group[f"share_of_k{a}_cluster"] >= 0.2].sort_values("videos", ascending=False)
            splits.append({f"k{a}_cluster": ca, f"k{a}_label": name_a[ca], "videos": int(group["videos"].sum()),
                           f"k{b}_parts": " | ".join(f"{r[f'k{b}_label']} ({r['videos']})"
                                                    for _, r in major.iterrows()),
                           "splits": len(major) >= 2})
        pd.DataFrame(splits).to_csv(out / f"splits_k{a}_k{b}.csv", index=False)
        lines.append(f"k={a} vs k={b}: ARI {adjusted_rand_score(la, lb):.3f}; "
                     f"{sum(s['splits'] for s in splits)} of {a} clusters split")
    return out, results, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare topic clusterings at several k values")
    parser.add_argument("--config", required=True)
    parser.add_argument("--k", type=int, nargs="+", required=True, help="k values, e.g. 8 11")
    args = parser.parse_args(argv)
    out, _, lines = compare(load_config(args.config), sorted(set(args.k)))
    for line in lines:
        print(line)
    print(f"wrote comparison tables to {out}")


if __name__ == "__main__":
    main()
