"""Decision logic: liveness -> fused match -> PRESENT / REVIEW / UNKNOWN / SPOOF.

Liveness has 3 zones (median margin of the scan window):
  margin <  SPOOF_BELOW                  -> SPOOF (not recorded)
  SPOOF_BELOW <= margin < LIVE_MIN       -> uncertain: never auto PRESENT, goes to REVIEW
  margin >= LIVE_MIN                     -> live, normal match rules apply
"""

import numpy as np

from app import fusion, liveness

# Placeholders, Phase 20 mein apne data se tune honge
T_HIGH = 0.45          # is se upar (aur baqi shartein) = PRESENT
T_LOW = 0.363          # is se neeche = UNKNOWN
MIN_GAP = 0.05         # top-1 aur top-2 ka farq, kam ho to REVIEW
MIN_FRAMES = 5         # is se kam usable frames = NO_FACE
FUSION_POWER = 1.0

# Liveness thresholds (debug_margin data: real median +1.5, phone median -3.2 / -6.3)
SPOOF_BELOW = -0.5                              # median isse neeche = SPOOF
LIVE_MIN = liveness.LIVENESS_MARGIN_THRESHOLD   # median isse upar = live (0.5)


def decide(window, roster_matrix):
    """window = pipeline.collect_window() ka output. roster_matrix = (N,128), L2-normalized."""
    n = len(window["embs"])
    if n < MIN_FRAMES:
        return {"status": "NO_FACE", "idx": None, "score": None, "gap": None,
                "margin": None, "n": n, "quality": None,
                "reason": f"only {n} usable frames"}

    margin = float(np.median(window["margins"]))
    quality = float(np.mean(window["quals"]))
    base = {"margin": margin, "n": n, "quality": quality}

    if margin < SPOOF_BELOW:
        return {**base, "status": "SPOOF", "idx": None, "score": None,
                "gap": None, "reason": f"liveness margin {margin:.2f}"}

    fused = fusion.fuse_weighted(window["embs"], window["quals"], power=FUSION_POWER)
    scores = roster_matrix @ fused
    order = np.argsort(scores)[::-1]
    idx = int(order[0])
    score = float(scores[idx])
    gap = float(score - scores[order[1]]) if len(order) > 1 else 1.0
    res = {**base, "idx": idx, "score": score, "gap": gap}

    if score < T_LOW:
        return {**res, "status": "UNKNOWN", "reason": "low match score"}

    reasons = []
    if score < T_HIGH:
        reasons.append("score in uncertain zone")
    if gap < MIN_GAP:
        reasons.append("top-2 too close")
    if margin < LIVE_MIN:
        reasons.append(f"liveness uncertain ({margin:.2f})")

    if reasons:
        return {**res, "status": "REVIEW", "reason": "; ".join(reasons)}
    return {**res, "status": "PRESENT", "reason": "auto"}