"""Attribution Vergence in bits. The last two axes are routes and output coordinates."""
import numpy as np


def _array(value):
    if np.iscomplexobj(value):
        raise ValueError("Expected a real attribution field")
    x = np.asarray(value, dtype=np.float64)
    if x.ndim < 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite, nonempty (..., routes, coordinates) data")
    return x


def _entropy(x, axes):
    mass = np.abs(x).sum(axis=axes)
    energy = np.square(x).sum(axis=axes)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * np.log2(mass) - np.log2(energy)


def components(field):
    """Return local log2 D before/after summing routes. Zero mass gives NaN."""
    x = _array(field)
    scale = np.abs(x).max(axis=(-2, -1), keepdims=True)
    x = x / np.where(scale > 0, scale, 1)
    post = x.sum(axis=-2)
    post_scale = np.abs(post).max(axis=-1, keepdims=True)
    post = post / np.where(post_scale > 0, post_scale, 1)
    return _entropy(x, (-2, -1)), _entropy(post, -1)


def vergence(field):
    """Return one signed local measurement per leading index."""
    pre, post = components(field)
    return pre - post


def module_vergence(field):
    """Reduce [samples, *nodes, routes, coordinates] to one score per sample."""
    x = _array(field)
    if x.ndim < 3:
        raise ValueError("Include a leading sample axis")
    x = x.reshape(len(x), -1, *x.shape[-2:])
    scale = np.abs(x).max(axis=(1, 2, 3), keepdims=True)
    weights = np.abs((x / np.where(scale > 0, scale, 1)).sum(axis=-2)).sum(axis=-1)
    scores = np.where(weights > 0, vergence(x), 0)
    total = weights.sum(axis=1)
    return np.divide((weights * scores).sum(axis=1), total,
                     out=np.zeros_like(total), where=total > 0)
