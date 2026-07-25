"""Name -> forecaster factory. All config-string dispatch lives here and nowhere else.

Consequence (house style §1.1 #6): the backtest engine has near-zero ``if`` branching
and reads as pure orchestration.

An unknown name RAISES ``KeyError`` listing what IS available. It never returns
``None`` -- a ``None`` model becomes an all-``nan`` forecast becomes a ``nan`` WRMSSE
row three stages later, and someone eventually deletes the row instead of the bug.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from models.protocols import Forecaster

ModelFactory = Callable[..., Forecaster]

_REGISTRY: dict[str, ModelFactory] = {}


class UnknownModelError(KeyError):
    """The requested model name is not registered."""


def register(name: str) -> Callable[[ModelFactory], ModelFactory]:
    """Decorator registering a factory under ``name``. Duplicate names are an error."""

    def deco(factory: ModelFactory) -> ModelFactory:
        if name in _REGISTRY:
            msg = f"model {name!r} is already registered by {_REGISTRY[name].__qualname__}"
            raise ValueError(msg)
        _REGISTRY[name] = factory
        return factory

    return deco


def available() -> list[str]:
    """Every registered model name, sorted."""
    return sorted(_REGISTRY)


def create_model(name: str, hp: dict[str, Any] | None = None, seed: int = 1337) -> Forecaster:
    """Instantiate a registered model.

    Raises :class:`UnknownModelError` -- a subclass of ``KeyError`` -- listing the
    available names, so a typo in ``cfg`` fails with the fix in the message.
    """
    if name not in _REGISTRY:
        msg = f"unknown model {name!r}; available: {', '.join(available()) or '(none registered)'}"
        raise UnknownModelError(msg)
    return _REGISTRY[name](hp=hp or {}, seed=seed)
