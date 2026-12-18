"""Aggregate limitations and paired uncertainty on a single evaluation recording."""

import numpy as np

from narracut.learning.policy import groups


def suffix_ceiling(units, truth, selected=None):
    """Upper bound on recall if no known retained token may be cut."""
    blocked = affected = mixed = 0
    flagged = flagged_tokens = 0
    for i, a, b in groups(units):
        y = truth[a:b]
        kept = np.flatnonzero(y == 0)
        if kept.size:
            n = int(np.sum(y[: kept[-1]] == 1))
            blocked += n
            affected += int(n > 0)
            if selected is not None and i in selected:
                flagged += int(n > 0)
                flagged_tokens += n
        mixed += int(np.any(y < 0))
    total = int(np.sum(truth == 1))
    return {
        "discardable_before_last_kept": blocked,
        "flagged_utterances": flagged if selected is not None else None,
        "flagged_tokens": flagged_tokens if selected is not None else None,
        "affected_utterances": affected,
        "utterances_with_masked_tokens": mixed,
        "max_recall_without_known_false_drops": 1 - blocked / total if total else None,
    }


def paired(units, truth, before, after, frames):
    """Resample whole five-minute blocks together for both policies, never single words."""
    block_frames = 300 * 48000
    n = (frames + block_frames - 1) // block_frames
    # Assign the entire take to its first word, including words across a block edge.
    onset = np.maximum.accumulate(np.where(units[:, 1] == 0, np.arange(len(units)), 0))
    block = np.minimum(units[onset, 2] // block_frames, n - 1)
    rng = np.random.default_rng(719)
    ids = rng.integers(0, n, size=(2000, n))

    def totals(mask):
        counts = np.bincount(block[mask], minlength=n)
        return counts[ids].sum(1)

    positives = totals(truth == 1)

    def rates(chosen):
        tp = totals(chosen & (truth == 1))
        fp = totals(chosen & (truth == 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array([tp / (tp + fp), tp / positives])

    delta = 100 * (rates(after) - rates(before))
    return {
        "method": "Paired bootstrap within one recording, 2000 draws of 5 min source blocks, percentile 95%, percentage points",
        "blocks": n,
        **{
            key: np.nanpercentile(d, [2.5, 97.5]).round(3).tolist()
            if n > 1 and np.isfinite(d).all()
            else None
            for key, d in zip(
                ("precision_delta_pp", "recall_delta_pp"), delta, strict=True
            )
        },
    }
