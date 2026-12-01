"""Select subject-specific cohorts (e.g. Gaming, Sports) from the general run, reproducibly.

    # compute signals, apply rules, resolve overlaps, write selections (+ evaluation if judgments exist)
    python -m modeling.subject_select run modeling/configs/subjects/gaming.json [more configs ...]
    # draw a blind validation sample for manual review (titles only, signals hidden)
    python -m modeling.subject_select sample modeling/configs/subjects/gaming.json --round 1

Universe: every video of the source run (the general k=18 run), so the snapshot, age window, and cleaning
are exactly those already approved. No model is fitted here; title embeddings come from the run's cache.

Signals per video (each one alone is never enough outside the core topic):
- ``core``: the video's general topic is one of the subject's ``core_topics``.
- ``kw``: the title matches the subject's keyword patterns (case-insensitive; Latin-script terms use word
  boundaries so e.g. ``boxing`` does not match ``unboxing``). ``keywords`` are specific (named games, leagues,
  dishes, play formats); ``weak_keywords`` are generic (e.g. "gaming") and only ever count as one signal.
  ``kw_strong`` marks a specific keyword match.
- ``emb``: cosine similarity to the core topics' centroid is at least the ``similarity_quantile`` of the core
  videos' own similarities.
- ``chan``: leave-one-out channel majority. Among the channel's OTHER videos (at least
  ``channel.min_other_videos``), the share with specific-keyword evidence is at least ``channel.min_share``.
  A video never supports itself, and with ``channel.evidence`` = ``keywords`` (the default) the signal never
  uses the general topic assignments, so it is independent of the ``core`` signal.

Rule: selected if (core and >= ``rule.core_min_signals`` of kw/emb/chan, or any signal in ``rule.core_sufficient``)
or (not core and >= ``rule.other_min_signals``, or any signal in ``rule.other_sufficient``), and, if
``rule.require_any`` is set, at least one of those signals (e.g. a specific keyword or channel majority), unless an exclusion pattern matches (and its ``unless`` pattern does not). Videos selected by several subjects
are assigned to one primary subject (see ``resolve_overlaps``).
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ["kw", "emb", "chan"]
SELECTED_STRATA = ["core_multi", "core_single", "recovered"]
NOT_SELECTED_STRATA = ["core_dropped", "near_miss", "excluded", "no_signal"]


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    cfg["_path"] = str(path)
    return cfg


def _resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def pattern(terms):
    """Join a list of regex terms into one case-insensitive pattern (non-capturing)."""
    return re.compile("|".join(f"(?:{t})" for t in terms), re.IGNORECASE) if terms else None


def matches(titles: pd.Series, terms) -> np.ndarray:
    rx = pattern(terms)
    if rx is None:
        return np.zeros(len(titles), dtype=bool)
    return np.array([bool(rx.search(t)) for t in titles.astype(str)], dtype=bool)


def load_universe(cfg):
    """Videos of the source run plus L2-normalized title embeddings (from the run's cache only)."""
    run = _resolve(cfg["source_run"])
    manifest = json.loads((run / "run_manifest.json").read_text())
    if manifest["topics"]["fingerprint"] != cfg["source_fingerprint"]:
        raise ValueError(f"{run} has topic fingerprint {manifest['topics']['fingerprint']}, "
                         f"config expects {cfg['source_fingerprint']}")
    videos = pd.read_csv(run / "videos.csv", dtype={"video_id": str, "channel_id": str})
    from .topics import _digest  # same cache key as the pipeline
    titles = [str(t) for t in videos["title"]]
    model = manifest["config"]["topics"]["model_name"]
    cache = _resolve(manifest["config"]["cache_dir"]) / f"embeddings_{model.replace('/', '_')}_{_digest(titles)[:16]}.npy"
    if not cache.exists():
        raise FileNotFoundError(f"embedding cache {cache} not found; re-run the source pipeline first")
    X = np.load(cache).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return videos, X


def channel_loo_share(channel_ids, positive):
    """Share of each video's channel-mates (excluding itself) that are positive, and their count."""
    df = pd.DataFrame({"c": channel_ids, "p": positive.astype(int)})
    n = df.groupby("c")["p"].transform("size") - 1
    pos = df.groupby("c")["p"].transform("sum") - df["p"]
    share = (pos / n.where(n > 0)).fillna(0.0)
    return share.to_numpy(), n.to_numpy()


def signals(cfg, videos, X) -> pd.DataFrame:
    titles = videos["title"].astype(str)
    core = videos["topic_cluster"].isin(cfg["core_topics"]).to_numpy()
    kw_strong = matches(titles, cfg["keywords"])
    kw = kw_strong | matches(titles, cfg.get("weak_keywords", []))
    centroid = X[core].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    sim = X @ centroid
    threshold = float(np.quantile(sim[core], cfg["similarity_quantile"]))
    emb = sim >= threshold
    ch = cfg["channel"]
    evidence = kw_strong if ch.get("evidence", "keywords") == "keywords" else (core | kw_strong)
    share, n_other = channel_loo_share(videos["channel_id"].to_numpy(), evidence)
    chan = (n_other >= ch["min_other_videos"]) & (share >= ch["min_share"])
    n_signals = kw.astype(int) + emb.astype(int) + chan.astype(int)
    rule = cfg["rule"]
    candidate = (core & (n_signals >= rule["core_min_signals"])) | (~core & (n_signals >= rule["other_min_signals"]))
    named = {"kw_strong": kw_strong, "kw": kw, "emb": emb, "chan": chan}
    for sig in rule.get("core_sufficient", []):
        candidate |= core & named[sig]
    for sig in rule.get("other_sufficient", []):
        candidate |= ~core & named[sig]
    if rule.get("require_any"):  # at least one "hard" signal (e.g. specific keyword or channel), never only soft ones
        candidate &= np.logical_or.reduce([named[sig] for sig in rule["require_any"]])

    excluded_by = pd.Series(pd.NA, index=videos.index, dtype="object")
    for ex in cfg.get("exclusions", []):
        terms = list(ex.get("patterns", []))
        if ex.get("patterns_from"):  # reuse another subject's specific keywords (e.g. video games for Sports)
            terms += load_config(_resolve(ex["patterns_from"]))["keywords"]
        hit = matches(titles, terms)
        if ex.get("unless"):
            hit &= ~matches(titles, ex["unless"])
        excluded_by[pd.isna(excluded_by) & hit & candidate] = ex["name"]
    excluded = excluded_by.notna().to_numpy()
    selected = candidate & ~excluded

    out = pd.DataFrame({
        "video_id": videos["video_id"], "channel_id": videos["channel_id"],
        "general_topic": videos["topic_cluster"], "core": core, "kw": kw, "kw_strong": kw_strong, "emb": emb, "chan": chan,
        "similarity": sim.round(4), "similarity_margin": (sim - threshold).round(4),
        "channel_other_videos": n_other, "channel_other_share": share.round(3), "n_signals": n_signals,
        "candidate": candidate, "excluded_by": excluded_by, "selected": selected,
    })
    out["stratum"] = np.select(
        [selected & core & (n_signals >= 2), selected & core, selected,
         excluded, core, n_signals >= 1],
        ["core_multi", "core_single", "recovered", "excluded", "core_dropped", "near_miss"], default="no_signal")
    out.attrs["similarity_threshold"] = threshold
    return out


def resolve_overlaps(results: dict, configs: dict) -> dict:
    """Assign videos selected by several subjects to one primary subject.

    Order: (1) explicit ``cede_to`` rules, e.g. Sports cedes a video to Gaming when Gaming's keyword signal
    matched (sports video games); (2) the subject whose core topic holds the video; (3) more signals;
    (4) larger similarity margin; (5) an exact tie goes to the subject listed first. Losing subjects mark the
    video ``assigned_elsewhere``.
    """
    names = list(results)
    sel = pd.DataFrame({s: results[s]["selected"].to_numpy() for s in names})
    multi = np.flatnonzero(sel.sum(axis=1).to_numpy() > 1)
    winner = {}
    for i in multi:
        contenders = [s for s in names if sel.at[i, s]]
        for s in list(contenders):
            for rule in configs[s].get("cede_to", []):
                other = rule["subject"]
                if other in contenders and bool(results[other].at[i, rule["when_other_signal"]]) and len(contenders) > 1:
                    contenders.remove(s)
                    break
        if len(contenders) > 1:
            core_holders = [s for s in contenders if results[s].at[i, "core"]]
            if core_holders:
                contenders = core_holders
        contenders.sort(key=lambda s: (int(results[s].at[i, "n_signals"]), float(results[s].at[i, "similarity_margin"])),
                        reverse=True)
        winner[i] = contenders[0]
    for s in names:
        r = results[s]
        r["primary_subject"] = np.where(r["selected"], s, "")
        lost = [i for i, w in winner.items() if w != s and r.at[i, "selected"]]
        r.loc[lost, "primary_subject"] = [winner[i] for i in lost]
        r["assigned_elsewhere"] = r["selected"] & (r["primary_subject"] != s)
        r["in_cohort"] = r["selected"] & ~r["assigned_elsewhere"]
    return results


# ---------------------------------------------------------------- validation sampling and estimation

def draw_sample(result, sizes: dict, seed: int, exclude_ids=()) -> pd.DataFrame:
    """Stratified random sample (strata from ``signals``), skipping ids already reviewed."""
    pool = result[~result["video_id"].isin(set(exclude_ids))]
    parts = []
    for stratum, n in sizes.items():
        g = pool[pool["stratum"] == stratum]
        if len(g):
            parts.append(g.sample(min(n, len(g)), random_state=seed))
    return pd.concat(parts)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def stratum_table(design, judged) -> pd.DataFrame:
    """Per design stratum: population, reviewed, relevant (yes), unsure, observed rate with Wilson 95% CI."""
    rows = []
    for stratum in SELECTED_STRATA + NOT_SELECTED_STRATA:
        pop = int((design["stratum"] == stratum).sum())
        j = judged[judged["design_stratum"] == stratum]
        yes = int((j["judgment"] == "yes").sum())
        n = len(j)
        lo, hi = wilson(yes, n)
        rows.append({"stratum": stratum, "selected_in_design": stratum in SELECTED_STRATA, "population": pop, "reviewed": n,
                     "relevant": yes, "unsure": int((j["judgment"] == "unsure").sum()),
                     "rate": yes / n if n else float("nan"), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def _ht(judged, n_selected, unsure_as_yes=False):
    """Horvitz-Thompson ratio estimates for the CURRENT selection from a stratified sample of the design."""
    y = (judged["judgment"] == "yes") | (unsure_as_yes & (judged["judgment"] == "unsure"))
    w = judged["weight"]
    sel = judged["selected_now"]
    precision = float((w * y)[sel].sum() / w[sel].sum()) if w[sel].sum() else float("nan")
    missed = float((w * y)[~sel].sum())
    tp = precision * n_selected
    recall = tp / (tp + missed) if tp + missed else float("nan")
    return precision, missed, recall


def estimate(result, judgments: pd.DataFrame, design=None, n_boot=2000, seed=0) -> dict:
    """Precision of the current selection and recall against the whole universe.

    ``design`` holds the strata of the rule the reviewed sample was DRAWN under (by default the current rule).
    Each reviewed video is weighted by its design stratum's population / reviewed count, so the estimate stays
    valid when the rule was revised after sampling (as long as that sample was not used to revise it).
    ``unsure`` counts as not relevant; the optimistic figure counts it as relevant. 95% intervals come from a
    stratified bootstrap over the reviewed videos.
    """
    design = result if design is None else design
    judged = judgments.merge(design[["video_id", "stratum"]].rename(columns={"stratum": "design_stratum"}),
                             on="video_id", how="inner")
    judged = judged.merge(result[["video_id", "selected"]].rename(columns={"selected": "selected_now"}), on="video_id")
    table = stratum_table(design, judged)
    pop = dict(zip(table["stratum"], table["population"]))
    cnt = judged["design_stratum"].value_counts()
    judged["weight"] = judged["design_stratum"].map(lambda h: pop[h] / cnt[h])
    n_sel = int(result["selected"].sum())
    out = {"table": table, "selected": n_sel, "reviewed": len(judged)}
    if judged.empty:
        return {**out, "precision": float("nan"), "precision_ci": (float("nan"),) * 2, "precision_unsure_as_yes": float("nan"),
                "est_missed": float("nan"), "est_missed_ci": (float("nan"),) * 2, "recall": float("nan"),
                "recall_ci": (float("nan"),) * 2, "unreviewed_strata": []}
    p, missed, recall = _ht(judged, n_sel)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in judged.groupby("design_stratum")]
    boots = []
    for _ in range(n_boot):
        b = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31))) for g in groups])
        boots.append(_ht(b, n_sel))
    boots = np.array(boots)
    q = lambda col: tuple(np.nanquantile(boots[:, col], [0.025, 0.975]))
    unreviewed = [h for h in table.loc[(table["population"] > 0) & (table["reviewed"] == 0), "stratum"]]
    return {**out, "precision": p, "precision_ci": q(0), "precision_unsure_as_yes": _ht(judged, n_sel, True)[0],
            "est_missed": missed, "est_missed_ci": q(1), "recall": recall, "recall_ci": q(2), "unreviewed_strata": unreviewed}


# ---------------------------------------------------------------- outputs

def out_dir(cfg):
    return _resolve(cfg["output_dir"]) / cfg["subject"]


def judgments_for(cfg) -> pd.DataFrame:
    frames = []
    for p in cfg.get("validation", {}).get("judgments", []):
        path = _resolve(p)
        if path.exists():
            frames.append(pd.read_csv(path, dtype={"video_id": str}))
    if not frames:
        return pd.DataFrame(columns=["video_id", "round", "judgment", "reason"])
    j = pd.concat(frames)
    if j["video_id"].duplicated().any():
        raise ValueError("a video is judged more than once across validation rounds")
    return j


def report(cfg, result, videos, ev, overlaps) -> str:
    in_cohort = result["in_cohort"]
    sub = videos[in_cohort.to_numpy()]
    lines = [f"# Selection report: {cfg['display_name']}", "",
             f"Config `{cfg['_path']}`; source run `{cfg['source_run']}` (fingerprint `{cfg['source_fingerprint']}`); "
             f"core topics {cfg['core_topics']}; similarity threshold {result.attrs['similarity_threshold']:.3f} "
             f"({cfg['similarity_quantile']:.0%} quantile of core videos).", "",
             "## Counts", "",
             f"- Universe: {len(result):,} videos. Core topic: {int(result['core'].sum()):,}.",
             f"- Rule selected {int(result['selected'].sum()):,}; excluded by patterns {int(result['excluded_by'].notna().sum()):,} "
             f"({', '.join(f'{k} {v}' for k, v in result['excluded_by'].value_counts().items()) or 'none'}).",
             f"- Assigned to another subject (overlap rule): {int(result['assigned_elsewhere'].sum()):,} "
             f"({', '.join(f'{k} {v}' for k, v in overlaps.items()) or 'none'}).",
             f"- **Retained in cohort: {int(in_cohort.sum()):,} videos from {sub['channel_id'].nunique():,} channels** "
             f"({int((in_cohort & result['core']).sum()):,} from the core topic, "
             f"{int((in_cohort & ~result['core']).sum()):,} recovered from other topics).", "",
             "", "| Stratum | Selected | Population | Reviewed | Relevant | Unsure | Rate | 95% CI |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in ev["table"].itertuples():
        rate = "" if r.reviewed == 0 else f"{r.rate:.0%}"
        ci = "" if r.reviewed == 0 else f"{r.ci_low:.0%}–{r.ci_high:.0%}"
        lines.append(f"| {r.stratum} | {'yes' if r.selected_in_design else 'no'} | {r.population:,} | {r.reviewed} | {r.relevant} | "
                     f"{r.unsure} | {rate} | {ci} |")
    lines[lines.index("| Stratum | Selected | Population | Reviewed | Relevant | Unsure | Rate | 95% CI |") - 1] = (
        f"Review design ({ev.get('design_note', '')}):\n")
    if ev["reviewed"]:
        lines += ["", "## Estimated quality (design-weighted estimate from the reviewed sample)", "",
                  f"- **Precision of the rule's selection: {ev['precision']:.1%}** (95% CI {ev['precision_ci'][0]:.1%}–"
                  f"{ev['precision_ci'][1]:.1%}; {ev['precision_unsure_as_yes']:.1%} if `unsure` counted as relevant).",
                  f"- Estimated relevant videos missed: {ev['est_missed']:,.0f} (95% CI {ev['est_missed_ci'][0]:,.0f}–"
                  f"{ev['est_missed_ci'][1]:,.0f}).",
                  f"- **Estimated recall: {ev['recall']:.1%}** (95% CI {ev['recall_ci'][0]:.1%}–{ev['recall_ci'][1]:.1%}).",
                  f"- Measured on review round(s) {ev.get('rounds')} ({ev['reviewed']} videos). Development rounds used to revise "
                  "the rule are not counted (re-scoring them would be in-sample).",
                  "- The recall interval understates uncertainty from the huge, sparsely reviewed `no_signal` stratum: "
                  "a single relevant video found there moves the estimate by thousands."
                  + (f" Unreviewed strata: {ev['unreviewed_strata']}." if ev["unreviewed_strata"] else "")]
    lines += ["", "## Cohort profile", "",
              f"- Non-English-looking titles: {sub['title'].map(_non_english).mean():.0%}; `#shorts` in title: "
              f"{sub['title'].astype(str).str.contains(r'#shorts?', case=False, regex=True).mean():.0%}; duration known: "
              f"{sub['duration_sec'].notna().mean():.1%}.",
              f"- Median age {sub['age_days'].median():.0f} days ({(sub['age_days'] < 30).mean():.0%} under 30 days); "
              f"median views/day {sub['views_per_day'].median():,.0f}; zero comments {(sub['comment_count'] == 0).mean():.0%}.",
              f"- Videos per channel: median {sub.groupby('channel_id').size().median():.0f}; largest channel "
              f"{sub.groupby('channel_id').size().max() / max(len(sub), 1):.1%} of the cohort.",
              "- Origin by general topic: " + "; ".join(f"{k} {v:,}" for k, v in sub['topic_label'].value_counts().items()), ""]
    return "\n".join(lines)


def _non_english(t):
    from .label_review import looks_non_english
    return looks_non_english(t)


def _merge(base, override):
    """Deep-merge ``override`` into a copy of ``base`` (used to rebuild a review round's sampling design)."""
    out = json.loads(json.dumps({k: v for k, v in base.items() if not k.startswith("_")}))
    out["_path"] = base.get("_path")
    for k, v in override.items():
        out[k] = _merge(out.get(k, {}), v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def check_design(design, d, round_no):
    """The rebuilt design must give every reviewed video the stratum it was sampled from."""
    f = d / f"review_round{round_no}_strata.csv"
    if not f.exists():
        return
    saved = pd.read_csv(f, dtype={"video_id": str})
    now = saved.merge(design[["video_id", "stratum"]], on="video_id", suffixes=("_saved", "_now"))
    bad = int((now["stratum_saved"] != now["stratum_now"]).sum())
    if bad:
        raise ValueError(f"round {round_no}: {bad} reviewed videos fall in a different stratum than when sampled; "
                         "set validation.round_designs to the rule the round was drawn under")


LOCK = ROOT / "modeling" / "configs" / "subjects" / "selection_lock.json"


def write_selection(cfg, keep, d):
    """Write selected_video_ids.csv, unless the subject is frozen in the lock file with different contents
    (then the new result goes to selected_video_ids.candidate.csv and the frozen file is left untouched)."""
    import hashlib
    data = keep.to_csv(index=False).encode()
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    frozen = lock.get(cfg["subject"])
    if frozen and hashlib.sha256(data).hexdigest() != frozen["sha256"]:
        (d / "selected_video_ids.candidate.csv").write_bytes(data)
        print(f"WARNING {cfg['subject']}: rule output differs from the frozen selection; frozen file kept, "
              "new result written to selected_video_ids.candidate.csv")
        return
    (d / "selected_video_ids.csv").write_bytes(data)


def run(config_paths):
    configs = {}
    results = {}
    videos = None
    for p in config_paths:
        cfg = load_config(p)
        if videos is None:
            videos, X = load_universe(cfg)
        configs[cfg["subject"]] = cfg
        results[cfg["subject"]] = signals(cfg, videos, X)
    resolve_overlaps(results, configs)
    summaries = {}
    for s, cfg in configs.items():
        r = results[s]
        d = out_dir(cfg)
        d.mkdir(parents=True, exist_ok=True)
        r.to_csv(d / "selection_signals.csv", index=False)
        keep = videos[r["in_cohort"].to_numpy()][["video_id"]]
        write_selection(cfg, keep, d)
        judged = judgments_for(cfg)
        val = cfg.get("validation", {})
        measure = val.get("measurement_rounds")
        if measure is not None:
            judged = judged[judged["round"].isin(measure)]
        rounds = sorted(judged["round"].unique().tolist())
        design = None
        if len(rounds) == 1 and str(rounds[0]) in val.get("round_designs", {}):
            design = signals(_merge(cfg, val["round_designs"][str(rounds[0])]), videos, X)
            check_design(design, d, rounds[0])
        elif len(rounds) == 1:
            check_design(r, d, rounds[0])
        ev = estimate(r, judged, design)
        ev["rounds"] = rounds
        ev["design_note"] = ("strata of the rule the sample was drawn under (see `round_designs` in the config)"
                             if design is not None else "strata of this rule")
        ev["table"].to_csv(d / "validation_strata.csv", index=False)
        overlaps = r.loc[r["assigned_elsewhere"], "primary_subject"].value_counts().to_dict()
        (d / "selection_report.md").write_text(report(cfg, r, videos, ev, overlaps), encoding="utf-8")
        (d / "selection_summary.json").write_text(json.dumps({
            "subject": s, "display_name": cfg["display_name"], "definition": cfg.get("definition"),
            "config": cfg["_path"], "retained": int(r["in_cohort"].sum()),
            "channels": int(videos.loc[r["in_cohort"].to_numpy(), "channel_id"].nunique()),
            "from_core_topic": int((r["in_cohort"] & r["core"]).sum()),
            "assigned_elsewhere": overlaps, "excluded_by_pattern": r["excluded_by"].value_counts().to_dict(),
            "measurement_rounds": ev.get("rounds"), "reviewed": ev["reviewed"],
            "precision": ev["precision"], "precision_ci": list(ev["precision_ci"]),
            "precision_unsure_as_relevant": ev["precision_unsure_as_yes"],
            "recall": ev["recall"], "recall_ci": list(ev["recall_ci"]),
            "unreviewed_strata": ev["unreviewed_strata"]}, indent=2, default=float))
        summaries[s] = {"retained": int(r["in_cohort"].sum()), "precision": ev["precision"], "recall": ev["recall"],
                        "precision_ci": ev["precision_ci"], "recall_ci": ev["recall_ci"]}
    return summaries


def sample(config_path, round_no, seed=None):
    cfg = load_config(config_path)
    videos, X = load_universe(cfg)
    r = signals(cfg, videos, X)
    seen = judgments_for(cfg)["video_id"].tolist()
    sizes = cfg["validation"]["sample_sizes"]
    s = draw_sample(r, sizes, seed if seed is not None else 1000 + round_no, exclude_ids=seen)
    s = s.merge(videos[["video_id", "title", "channel_name"]], on="video_id")
    s = s.sample(frac=1, random_state=round_no)  # blind order: reviewers do not see strata or signals
    d = out_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    blind = s[["video_id", "title", "channel_name"]].assign(round=round_no, judgment="", reason="")
    blind.to_csv(d / f"review_round{round_no}_blind.csv", index=False)
    s[["video_id", "stratum"]].to_csv(d / f"review_round{round_no}_strata.csv", index=False)
    return d / f"review_round{round_no}_blind.csv", len(s)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Reproducible subject-cohort selection from the general run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("configs", nargs="+")
    b = sub.add_parser("sample")
    b.add_argument("config")
    b.add_argument("--round", type=int, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        for s, v in run(args.configs).items():
            print(f"{s}: retained {v['retained']:,}; precision {v['precision']:.1%} "
                  f"({v['precision_ci'][0]:.0%}-{v['precision_ci'][1]:.0%}); recall {v['recall']:.1%} "
                  f"({v['recall_ci'][0]:.0%}-{v['recall_ci'][1]:.0%})")
    else:
        path, n = sample(args.config, args.round)
        print(f"wrote {n} videos to {path}")


if __name__ == "__main__":
    main()
