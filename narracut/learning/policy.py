"""Convert word scores into reversible suffix proposals with explicit abstention."""

import itertools

import numpy as np
from scipy.special import betaincinv


def with_human_labels(y, human):
    """Replace weak unit labels with recovered human labels wherever those are known.

    `human` is a .npy from partial_reference: 0 keep, 1 cut, -1 unknown. Unknown units
    keep their weak label. Returns the labels and a provenance summary for the manifest.
    """
    if human is None:
        return y, None
    from narracut import digest

    h = np.load(human)
    if h.shape != y.shape or not np.isin(h, (-1, 0, 1)).all():
        raise ValueError("Human labels must align with the training units")
    known = h >= 0
    changed = known & (h != y)
    return np.where(known, h, y), {
        "labels": digest(human),
        "known": int(known.sum()),
        "changed": int(changed.sum()),
        "to_cut": int(np.sum(changed & (h == 1))),
        "to_keep": int(np.sum(changed & (h == 0))),
    }


def labels(units, spans, *, whole=False):
    """Use the central half or entire duration of each token. Mask partial and zero-duration observations."""
    ranges = np.asarray(spans, dtype=np.int64)
    if (
        ranges.ndim != 2
        or ranges.shape[1] != 2
        or not len(ranges)
        or np.any(ranges[:, 0] < 0)
        or np.any(ranges[:, 0] >= ranges[:, 1])
        or np.any(ranges[1:, 0] < ranges[:-1, 1])
    ):
        raise ValueError("Expected monotone, disjoint source spans")
    a, b = units[:, 2:4].T
    margin = 0 if whole else (b - a) // 4
    a, b = a + margin, b - margin
    left = np.searchsorted(ranges.ravel(), a, side="right")
    right = np.searchsorted(ranges.ravel(), b - 1, side="right")
    return np.where((left == right) & (a < b), 1 - left % 2, -1)


def groups(units):
    cuts = np.r_[0, np.flatnonzero(np.diff(units[:, 0])) + 1, len(units)]
    for a, b in itertools.pairwise(cuts):
        yield int(units[a, 0]), int(a), int(b)


def decide(units, probs, threshold):
    """Only contiguous tails can be dropped. A low score vetoes the rest of that cut."""
    if (
        probs.shape != (len(units),)
        or not np.isfinite(threshold)
        or threshold < 0
        or not np.isfinite(probs).all()
        or np.any((probs < 0) | (probs > 1))
    ):
        raise ValueError("Invalid scores")
    decisions = {}
    mask = np.zeros(len(units), bool)
    for i, a, b in groups(units):
        if probs[b - 1] < threshold:
            continue
        k = b - 1
        while k > a and probs[k - 1] >= threshold:
            k -= 1
        decisions[i] = k - a
        mask[k:b] = True
    return decisions, mask


def metrics(units, truth, mask):
    known = truth >= 0
    total = int(np.sum(truth == 1))
    correct = int(np.sum((truth == 1) & mask))
    wrong = int(np.sum((truth == 0) & mask))
    unknown = int(np.sum(mask & ~known))
    events = failures = ambiguous = 0
    for _, a, b in groups(units):
        if not mask[b - 1]:
            continue
        events += 1
        failures += int(np.any(mask[a:b] & (truth[a:b] == 0)))
        ambiguous += int(np.any(mask[a:b] & ~known[a:b]))
    return {
        "cuts": events,
        "cuts_touching_kept": failures,
        "cuts_touching_uncertain": ambiguous,
        "correctly_dropped": correct,
        "wrongly_dropped": wrong,
        "discardable": total,
        "masked": int((~known).sum()),
        "masked_dropped": unknown,
        "pessimistic_precision": correct / (correct + wrong + unknown)
        if correct + wrong + unknown
        else None,
        "precision": correct / (correct + wrong) if correct + wrong else None,
        "recall": correct / total if total else None,
    }


def threshold_for(units, truth, probs, precision=0.995):
    """Conservative calibration screen only. Correlated tokens do not certify new sessions."""
    grid = np.r_[np.arange(0.5, 0.99, 0.01), 0.99, 0.995, 0.999, 0.9999]
    for t in grid:
        _, mask = decide(units, probs, t)
        tp = np.sum(mask & (truth == 1))
        # One-sided exact binomial screen with a Bonferroni correction over thresholds.
        # Treat every unknown as a possible error. Temperature fitting shares these data.
        possible_errors = np.sum(mask & (truth != 1))
        if (
            tp >= 50
            and betaincinv(tp, possible_errors + 1, 0.05 / len(grid)) >= precision
        ):
            return float(t)
    return 1.01


def candidates(parts, units, scores, rules, draft, consensus):
    """Select whole utterances to audition before seeing any reference."""
    for i, a, b in groups(units):
        peak = max(scores[a:b])
        if i in consensus:
            reason = "agreement"
        elif i in draft or i in rules:
            reason = "disagreement"
        elif peak >= 0.1 or not parts[i]["words"]:
            reason = "uncertain"
        else:
            continue
        yield i, peak, reason
