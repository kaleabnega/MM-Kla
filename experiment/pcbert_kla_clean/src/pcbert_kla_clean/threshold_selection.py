"""Training-only threshold selection for binary site predictions."""

from __future__ import annotations

import numpy as np


def mcc_threshold(labels, scores) -> tuple[float, float]:
    """Select the MCC-maximizing cutoff, preferring the one nearest 0.5 on ties."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if (labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores) or
            len(labels) == 0 or not np.isin(labels, (0, 1)).all() or
            len(np.unique(labels)) != 2 or not np.isfinite(scores).all() or
            np.any((scores < 0) | (scores > 1))):
        raise ValueError("Expected finite binary labels and probability scores")
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    positives = labels[order].astype(np.int64)
    last = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), len(scores) - 1]
    tp = np.cumsum(positives)[last].astype(np.float64)
    fp = (last + 1 - tp).astype(np.float64)
    fn = float(positives.sum()) - tp
    tn = float(len(labels) - positives.sum()) - fp
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denominator,
                    out=np.zeros_like(tp), where=denominator > 0)
    best = np.flatnonzero(mcc == mcc.max())
    best = best[np.argmin(np.abs(ordered_scores[last[best]] - 0.5))]
    return float(ordered_scores[last[best]]), float(mcc[best])
