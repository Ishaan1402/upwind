"""Small, dependency-free statistics for benchmark reports."""

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> Tuple[Optional[float], Optional[float]]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo, hi = c - h, c + h
    return (0.0 if lo < 1e-12 else lo), min(1.0, hi)


def rate(k: int, n: int) -> Dict[str, Optional[float]]:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "value": (k / n) if n else None, "lo": lo, "hi": hi}


def confusion(pairs: Iterable[Tuple[bool, bool]]) -> Dict[str, object]:
    """pairs of (actual_positive, predicted_positive). Positive = unsupported answer."""
    tp = fp = fn = tn = 0
    for actual, predicted in pairs:
        if actual and predicted:
            tp += 1
        elif actual:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision == 0 or recall == 0 else None)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n,
        "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn),
        "specificity": rate(tn, tn + fp), "accuracy": rate(tp + tn, n),
        "f1": f1,
    }


def bootstrap_f1(pairs: Sequence[Tuple[bool, bool]], reps: int = 2000, seed: int = 7) -> Tuple[Optional[float], Optional[float]]:
    if not pairs:
        return None, None
    rng = random.Random(seed)
    vals: List[float] = []
    for _ in range(reps):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        f1 = confusion(s)["f1"]
        if f1 is not None:
            vals.append(f1)
    if not vals:
        return None, None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p-value for paired disagreements b (base only) vs c (candidate only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def kappa(pairs: Sequence[Tuple[bool, bool]]) -> Optional[float]:
    n = len(pairs)
    if not n:
        return None
    agree = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return None if expected == 1 else (agree - expected) / (1 - expected)


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)
