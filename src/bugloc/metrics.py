"""Hit@k, MRR and paired bootstrap intervals over per-issue ranks."""
import numpy as np


def gold_rank(scores: dict[str, float], gold: frozenset[str]) -> int | None:
    """1-based rank of the first gold file. Non-gold files tied with it go first.

    `scores` holds retrieved files only; None means no gold file was retrieved.
    """
    found = [scores[g] for g in gold if g in scores]
    if not found:
        return None
    best = max(found)
    return 1 + sum(1 for f, s in scores.items() if s >= best and f not in gold)


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    out = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in (1, 5, 10)}
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return {**out, "n": n}


def per_issue(ranks: list[int | None], metric: str) -> np.ndarray:
    if metric == "mrr":
        return np.array([0.0 if r is None else 1 / r for r in ranks])
    k = int(metric.split("@")[1])
    return np.array([float(r is not None and r <= k) for r in ranks])


def paired_bootstrap(a, b, metric: str, samples: int = 10_000, seed: int = 0) -> dict[str, float]:
    """Mean of (a - b) with a 95% interval, resampling issues."""
    diff = per_issue(a, metric) - per_issue(b, metric)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (samples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high)}
