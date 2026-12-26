import numpy as np
TUNED_DIMS = ["D", "L", "P", "O", "T", "SEM"]
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6]
ALPHAS = [round(a, 2) for a in np.arange(0, 1.01, 0.1)]

def norm(w):
    s = sum(w.values()) or 1.0
    return {k: v / s for k, v in w.items()}

def tune_weights(pre, alpha, passes=3, signal="hybrid"):
    from travelmate.evaluate import run
    w = {d: 1.0 / len(TUNED_DIMS) for d in TUNED_DIMS}
    best = run(pre, w, alpha=alpha, signal=signal)["NDCG@5"]
    for _ in range(passes):
        improved = False
        for d in TUNED_DIMS:
            for v in GRID:
                trial = norm({**w, d: v})
                m = run(pre, trial, alpha=alpha, signal=signal)["NDCG@5"]
                if m > best + 1e-9:
                    best, w, improved = m, trial, True
        if not improved:
            break
    return w, best

def tune_alpha(pre, weights):
    from travelmate.evaluate import run
    best, ba = -1, None
    for a in ALPHAS:
        m = run(pre, weights, alpha=a)["NDCG@5"]
        if m > best:
            best, ba = m, a
    return ba, best
