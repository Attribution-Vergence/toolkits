"""Scoped model capture with explicit bindings and exception-safe cleanup."""

import random
from contextlib import contextmanager

import numpy as np
import torch

from .sites import CapturedTensors


@contextmanager
def preserve_measurement_state(model):
    """Research measurements must not perturb a training continuation."""
    modes = [(module, module.training) for module in model.modules()]
    gradients = [(parameter, parameter.grad) for parameter in model.parameters()]
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training
        for parameter, gradient in gradients:
            parameter.grad = gradient
        python, numpy, cpu, cuda = rng
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


class CaptureSession:
    def __init__(self, model, sites, *, preserve_rng=True):
        self.model = model
        self.sites = tuple(sites)
        if not self.sites or len({site.name for site in self.sites}) != len(self.sites):
            raise ValueError("Capture requires non-empty sites with distinct names")
        self.bindings = {}
        for site in self.sites:
            for binding in site.spec.bindings:
                old = self.bindings.get(binding.key)
                if old is not None and (old.module is not binding.module or old != binding
                                        or old.transform is not binding.transform):
                    raise ValueError(f"Conflicting shared capture key {binding.key}")
                self.bindings[binding.key] = binding
        self.preserve_rng = preserve_rng
        self._entered = False
        self._raw = {}
        self._handles = []

    def _hook(self, binding):
        def hook(module, args, kwargs, output=None):
            if binding.key in self._raw:
                raise ValueError(f"Capture node {binding.key!r} ran more than once; declare invocation semantics")
            self._raw[binding.key] = binding.extract(args, kwargs, output)
        return hook

    def __enter__(self):
        if self._entered:
            raise RuntimeError("CaptureSession is not reentrant")
        self._entered = True
        self._modes = [(module, module.training) for module in self.model.modules()]
        self._proxy_state = []
        self._rng = None
        try:
            if self.preserve_rng:
                self._rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                             torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)
            self.model.eval()
            for module in self.model.modules():
                if hasattr(module, "captured_output") or hasattr(module, "captured_grad"):
                    attrs = {key: getattr(module, key) for key in ("captured_output", "captured_grad", "value_buffer") if hasattr(module, key)}
                    had_flag = hasattr(module, "_interpret_capture_enabled")
                    self._proxy_state.append((module, attrs, had_flag, getattr(module, "_interpret_capture_enabled", None)))
                    module._interpret_capture_enabled = False
                    for key in attrs:
                        setattr(module, key, None)
            for binding in self.bindings.values():
                if binding.side == "input":
                    handle = binding.module.register_forward_pre_hook(self._hook(binding), with_kwargs=True)
                else:
                    handle = binding.module.register_forward_hook(self._hook(binding), with_kwargs=True)
                self._handles.append(handle)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def measure(self, model_input, score_fn):
        if not self._entered:
            raise RuntimeError("CaptureSession must be entered before measurement")
        self._raw.clear()
        try:
            with torch.enable_grad():
                path_input = model_input.detach().requires_grad_(True)
                score = score_fn(self.model(path_input))
                if not torch.is_tensor(score) or not score.requires_grad:
                    raise ValueError("Attribution objective must be a differentiable tensor")
                missing = set(self.bindings) - set(self._raw)
                if missing:
                    raise ValueError(f"Capture nodes did not execute: {sorted(missing)}")
                targets = {id(self._raw[key]): self._raw[key] for key, binding in self.bindings.items()
                           if binding.gradient and self._raw[key].requires_grad}
                gradients = torch.autograd.grad(
                    score, tuple(targets.values()), grad_outputs=torch.ones_like(score),
                    allow_unused=True, create_graph=False, retain_graph=False,
                ) if targets else ()
            by_tensor = dict(zip(targets, gradients))
            values, grads = {}, {}
            for key, binding in self.bindings.items():
                raw = self._raw[key]
                if raw.ndim < 1 or not -raw.ndim <= binding.batch_dim < raw.ndim:
                    raise ValueError(f"{key}: invalid declared sample axis")
                if raw.shape[binding.batch_dim] != model_input.shape[0]:
                    raise ValueError(f"{key}: declared sample axis does not match model input")
                values[key] = raw.detach().movedim(binding.batch_dim, 0)
                if binding.gradient:
                    gradient = by_tensor.get(id(raw))
                    grads[key] = (torch.zeros_like(raw) if gradient is None else gradient.detach()).movedim(binding.batch_dim, 0)
            captured = CapturedTensors(values, grads)
            return {site.name: site.observe(captured) for site in self.sites}
        finally:
            self._raw.clear()
            for module, attrs, _, _ in self._proxy_state:
                for key in attrs:
                    setattr(module, key, None)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
            self._raw.clear()
            for module, attrs, had_flag, flag in self._proxy_state:
                for key, value in attrs.items():
                    setattr(module, key, value)
                if had_flag:
                    module._interpret_capture_enabled = flag
                elif hasattr(module, "_interpret_capture_enabled"):
                    delattr(module, "_interpret_capture_enabled")
            for module, training in self._modes:
                module.training = training
            if self._rng is not None:
                python, numpy, cpu, cuda = self._rng
                random.setstate(python)
                np.random.set_state(numpy)
                torch.set_rng_state(cpu)
                if cuda is not None:
                    torch.cuda.set_rng_state_all(cuda)
        finally:
            self._proxy_state.clear()
            self._modes.clear()
            self._rng = None
            self._entered = False
        return False
