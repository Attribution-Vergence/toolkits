"""Held-out evaluation for Grokking and generative transfer experiments."""
from itertools import combinations
import numpy as np
from scipy.stats import rankdata


def choose(values):
    if not np.isfinite(values).all():
        raise ValueError("A response is undefined. Check for constant sites or collinearity.")
    maxima = values.max(axis=-1, keepdims=True)
    return np.isclose(values, maxima, rtol=1e-12, atol=1e-12).argmax(axis=-1)


def weighted_rank(x, weights):
    _, groups = np.unique(x, return_inverse=True)
    mass = np.bincount(groups, weights=weights)
    return (mass.cumsum() - mass / 2)[groups]


def grok_scores(values, behavior, phase, run):
    _, ids, count = np.unique(run, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(count) * count[ids])
    x = np.column_stack((behavior, values))
    centered = x - weights @ x
    variance = weights @ (centered ** 2)
    between = np.zeros(values.shape[1])
    for label in np.unique(phase):
        mask = phase == label
        between += (weights[mask] @ centered[mask, 2:]) ** 2 / weights[mask].sum()
    ranks = np.column_stack([weighted_rank(col, weights) for col in x.T])
    def correlations(matrix):
        norm = np.sqrt(weights @ (matrix ** 2))
        scaled = matrix / norm
        return (scaled[:, :2] * weights[:, None]).T @ scaled[:, 2:]
    rho = np.abs(correlations(ranks - weights @ ranks))
    r2 = correlations(centered) ** 2
    return np.stack((between / variance[2:], rho[0], r2[0], rho[1], r2[1]))


def grokking(data, values):
    """Evaluate a checkpoint x candidate-site array on ten held-out seed splits."""
    seed, run, phase = data["seed"], data["run_id"], data["phase"]
    y = np.column_stack((data["train_accuracy"], data["val_accuracy"]))
    if values.ndim != 2 or len(values) != len(seed) or values.shape[1] == 0:
        raise ValueError("Expected one row per checkpoint and one column per site")
    folds = []
    for pair in combinations(range(5), 2):
        select = np.isin(seed, pair)
        train, test = [grok_scores(values[m], y[m], phase[m], run[m]) for m in (select, ~select)]
        folds.append(test[np.arange(5), choose(train)])
    return np.mean(folds, axis=0)


def normalize(x):
    centered = x - x.mean(axis=1, keepdims=True)
    return centered / np.linalg.norm(centered, axis=1, keepdims=True)


def profiles(x, similarity, tp, generator, source_index):
    centered = x - x.mean(axis=1, keepdims=True)
    between = sum((generator == g).sum() * centered[:, generator == g].mean(axis=1)**2
                  for g in np.unique(generator))
    eta = between / (centered**2).sum(axis=1)
    matrix = np.concatenate((x, similarity, np.broadcast_to(tp[None, :, None],
                             (*x.shape[:2], 1))), axis=2)
    size = x.shape[-1]
    result = [eta]
    transfer = []
    for ranked in (True, False):
        z = normalize(rankdata(matrix, axis=1) if ranked else matrix)
        features = z[:, :, :size]
        control = z[:, :, size + source_index]
        def dot(y):
            return np.einsum("bcs,bc->bs", features, y)
        def statistic(r):
            return np.abs(r) if ranked else r**2
        result.append(statistic(dot(z[:, :, -1])))
        xc = dot(control)
        for index in range(3):
            if index == source_index:
                continue
            y = z[:, :, size + index]
            yc = (y * control).sum(axis=1)[:, None]
            denom = np.sqrt(np.maximum(0, (1 - xc**2) * (1 - yc**2)))
            if np.any(denom <= 1e-12):
                raise ValueError("Undefined partial correlation")
            transfer.append(statistic(np.clip((dot(y) - xc * yc) / denom, -1, 1)))
    return np.stack(result + transfer, axis=1)


def adversarial(data, source, values, splits):
    """Score one source with shape [120 configurations, 100 images, sites]."""
    if values.ndim != 3 or values.shape[:2] != (120, 100) or values.shape[2] == 0:
        raise ValueError("Expected [120, 100, sites]")
    if splits.ndim != 2 or splits.shape[1] != 100 or splits.dtype != bool or not len(splits):
        raise ValueError("Expected nonempty Boolean image partitions")
    for label in np.unique(data["labels"]):
        if not np.all(splits[:, data["labels"] == label].sum(axis=1) == 5):
            raise ValueError("Unbalanced image partition")
    idx = data["models"].tolist().index(source)
    x = np.concatenate((values, data["similarities"]), axis=2)
    flat = x.transpose(1, 0, 2).reshape(100, -1)
    tp, generator = data["tp"], data["generator"]
    totals = np.zeros(7)
    for start in range(0, len(splits), 100):
        mask = splits[start:start + 100]
        weights = np.stack((mask, ~mask), axis=1).reshape(-1, 100) / 50
        means = (weights @ flat).reshape(len(weights), 120, -1)
        scores = profiles(means[:, :, :-3], means[:, :, -3:], tp, generator, idx)
        selected = choose(scores)
        held_out = scores[np.arange(len(weights))[:, None] ^ 1, np.arange(7), selected]
        totals += held_out.sum(axis=0)
    avg = totals / (2 * len(splits))
    return np.r_[avg[:3], avg[3:5].mean(), avg[5:].mean()]
