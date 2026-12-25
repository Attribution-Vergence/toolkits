"""Routing increment backends and explicit accumulation capabilities."""

from dataclasses import dataclass

from .kernels import form_local_increment as _form_increment


@dataclass(frozen=True)
class BackendCapabilities:
    streaming_field: bool
    factorized_reconstruction: bool
    materialized_field: bool


class DynamicRoutingBackend:
    kind = "dynamic"
    capabilities = BackendCapabilities(True, True, True)

    def increment(self, transition, *, mode, track_components=False):
        if transition.routing.current.kind != self.kind:
            raise TypeError("Dynamic backend requires dynamic routing coefficients")
        return _form_increment(transition, mode=mode, track_components=track_components)


class FixedRoutingBackend:
    kind = "fixed"
    capabilities = BackendCapabilities(True, False, True)

    def increment(self, transition, *, mode, track_components=False):
        if transition.routing.current.kind != self.kind:
            raise TypeError("Fixed backend requires a fixed routing descriptor")
        return _form_increment(transition, mode=mode, track_components=track_components)


def routing_backend(kind):
    if kind == "dynamic":
        return DynamicRoutingBackend()
    if kind == "fixed":
        return FixedRoutingBackend()
    raise ValueError(f"Unsupported routing backend kind: {kind}")


def form_local_increment(transition, *, mode="full_transition", track_components=False):
    return routing_backend(transition.routing.current.kind).increment(
        transition, mode=mode, track_components=track_components,
    )
