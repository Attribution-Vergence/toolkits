"""Endpoint path capture, independent of metric-specific hooks and layouts."""

from .capture import CaptureSession
from .paths import refine_piecewise_path


def run_endpoint_path(model, path_samples, *, sites, consumers, score_fn,
                      n_steps, method="gausslegendre", stream_batch_size=1):
    """Typed consumers receive canonical module observations.

    Storage strategy and statistic configuration belong to consumers, not the
    capture session. The callback receives (model_output, path_count, samples).
    """
    sites = tuple(sites)
    if set(consumers) != {site.name for site in sites}:
        raise ValueError("Consumer names must match site identities")
    for consumer in consumers.values():
        if not callable(getattr(consumer, "observe_module_batch", None)):
            raise TypeError("Endpoint consumer must implement observe_module_batch")
    if stream_batch_size < 1:
        raise ValueError("stream_batch_size must be positive")
    path_points = refine_piecewise_path(path_samples, n_steps=n_steps, method=method)
    sample_count = path_points.shape[1]
    latest = {}
    with CaptureSession(model, sites) as session:
        for start in range(0, len(path_points), stream_batch_size):
            points = path_points[start:start + stream_batch_size]
            count = len(points)
            model_input = points.reshape(count * sample_count, *points.shape[2:])
            observations = session.measure(
                model_input, lambda output: score_fn(output, count, sample_count),
            )
            for name, observation in observations.items():
                consumer = consumers[name]
                consumer.observe_module_batch(
                    observation, path_points=count, sample_count=sample_count,
                )
                latest[name] = observation.at_time(count - 1, width=sample_count)
    return latest
