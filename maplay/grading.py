"""Grading warning signs: block groups for fitting, out-of-group predictions, AUROC with block-bootstrap ranges,
and calibration (notebook 04).

Neighbouring tiles look alike, so everything that is resampled or held out is a whole 512 m test block, never a tile.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def deal_blocks(blocks, lake, rugged, n_groups=5):
    """Deal the test blocks into n_groups groups in turn, after sorting them by how many lake and rugged tiles they
    hold, so every group gets a similar share of lakes and rugged ground. blocks: block id per tile; lake, rugged: bool
    per tile. Returns the group of each tile."""
    ids = np.unique(blocks)
    n_lake = np.array([lake[blocks == b].sum() for b in ids])
    n_rug = np.array([rugged[blocks == b].sum() for b in ids])
    order = np.lexsort((ids, -n_rug, -n_lake))  # most lake tiles first, then most rugged, then by id
    group_of = dict(zip(ids[order], np.arange(len(ids)) % n_groups))
    return np.array([group_of[b] for b in blocks])


def _logistic(C):
    """Logistic regression held back by C (smaller = simpler). Newer scikit-learn spells C as alpha = 1 / C."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1 / C, max_iter=3000)
    return LogisticRegression(C=C, max_iter=3000)


def out_of_group(X, y, group, C=1.0, rows=None):
    """Probabilities from a logistic regression fitted on the other groups, for each group in turn.

    X: (n, features); y: 0/1; group: group per row; rows: bool, the rows to fit and predict (others get NaN).
    A group whose training rows hold only one class gets the training share as its prediction."""
    X = np.asarray(X, dtype=np.float64)
    X = X.reshape(len(X), -1)
    y = np.asarray(y, float)
    rows = ~np.isnan(y) if rows is None else np.asarray(rows, bool) & ~np.isnan(y)
    y = np.where(rows, y, 0).astype(int)
    p = np.full(len(y), np.nan)
    for g in np.unique(group[rows]):
        tr, te = rows & (group != g), rows & (group == g)
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        fit = make_pipeline(StandardScaler(), _logistic(C)).fit(X[tr], y[tr])
        p[te] = fit.predict_proba(X[te])[:, 1]
    return p


def _auroc_weighted(score, y, W):
    """AUROC for each row of weights W (resamples x n). Ties count half."""
    order = np.argsort(score, kind="mergesort")
    s, yy, W = score[order], y[order].astype(bool), W[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    pos = np.add.reduceat(W * yy, starts, axis=1)
    neg = np.add.reduceat(W * ~yy, starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def block_weights(blocks, n_boot=1000, seed=0):
    """Resample the blocks with replacement: (n_boot, n) weights, how often each row's block was drawn."""
    ids, inv = np.unique(blocks, return_inverse=True)
    counts = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
    return counts[:, inv]


def auroc(score, y, blocks, n_boot=1000, seed=0, baseline=None, chunk=100):
    """AUROC of score for y (1 = flagged; higher score = more risk), with a 95% range from resampling blocks.

    With baseline (another score for the same rows), also the gain over it, with its own range: both are
    computed on the same resamples. Rows where a score is NaN are left out. Returns a dict."""
    score, y = np.asarray(score, float), np.asarray(y, float)
    ok = ~np.isnan(score) & ~np.isnan(y)
    if baseline is not None:
        baseline = np.asarray(baseline, float)
        ok &= ~np.isnan(baseline)
    score, y, blocks = score[ok], y[ok], np.asarray(blocks)[ok]
    out = dict(n=int(ok.sum()), flagged=int(y.sum()))
    if y.min() == y.max():
        return {**out, "auroc": np.nan, "lo": np.nan, "hi": np.nan}
    one = np.ones((1, len(y)))
    W = block_weights(blocks, n_boot, seed)
    boots = lambda sc: np.concatenate([_auroc_weighted(sc, y, W[i:i + chunk]) for i in range(0, n_boot, chunk)])
    pct = lambda a, q: np.nanpercentile(a, q) if n_boot else np.nan  # n_boot = 0: no ranges, just the AUROC
    boot = boots(score) if n_boot else None
    out.update(auroc=_auroc_weighted(score, y, one)[0], lo=pct(boot, 2.5), hi=pct(boot, 97.5))
    if baseline is not None:
        b = baseline[ok]
        gain = boot - boots(b) if n_boot else None
        out.update(gain=out["auroc"] - _auroc_weighted(b, y, one)[0], gain_lo=pct(gain, 2.5), gain_hi=pct(gain, 97.5))
    return out


def weighted_rate(flag, weight, blocks, n_boot=1000, seed=0):
    """Weighted share of flagged rows (re-weighted to the real mix of ground), with a 95% range from resampling blocks."""
    flag, weight = np.asarray(flag, float), np.asarray(weight, float)
    W = block_weights(blocks, n_boot, seed) * weight
    boot = (W * flag).sum(1) / W.sum(1)
    return (weight * flag).sum() / weight.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def calibration(pred, real, n_bins=10):
    """Holes sorted by predicted risk into n_bins equal groups: mean predicted and mean real share per group,
    and the calibration error (the average gap, weighted by holes)."""
    pred, real = np.asarray(pred, float), np.asarray(real, float)
    ok = ~np.isnan(pred) & ~np.isnan(real)
    pred, real = pred[ok], real[ok]
    bins = np.array_split(np.argsort(pred, kind="mergesort"), n_bins)
    p = np.array([pred[b].mean() for b in bins])
    r = np.array([real[b].mean() for b in bins])
    n = np.array([len(b) for b in bins])
    return p, r, float((n * np.abs(p - r)).sum() / n.sum())


def wilson(k, n, z=1.96):
    """95% range for a share k/n (Wilson score interval), for counts too small for the normal approximation."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - half, centre + half
