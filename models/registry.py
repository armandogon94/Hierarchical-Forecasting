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


# ─────────────────────────────────────────────────────────────────────────────
# Registry population
#
# The registry fills up when the modules carrying @register are imported. Doing
# that with bare side-effect imports at the top of backtest/engine.py does not
# survive contact with a linter: those imports look unused, `ruff --fix` deleted
# them once, and every model name silently became
#     UnknownModelError: available: (none registered)
#
# An import whose only purpose is a side effect should live inside a function
# whose NAME is that purpose.
# ─────────────────────────────────────────────────────────────────────────────

_MODEL_MODULES = ("models.baselines", "models.gbm", "models.deep")


def load_all_models(*, include_deep: bool = False) -> list[str]:
    """Import every model module so the registry is populated. Returns the names.

    ``include_deep`` is opt-in: importing ``models.deep`` imports torch, and torch in
    the same process as LightGBM is a MEASURED SIGSEGV (docs/adr/0012).
    """
    import importlib

    for name in _MODEL_MODULES:
        if name == "models.deep" and not include_deep:
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as exc:
            # models/deep.py is optional and not implemented. A missing OPTIONAL module is
            # tolerable; a missing required one is not, so re-raise unless it is the
            # module itself that is absent.
            if exc.name != name:
                raise
    return available()
