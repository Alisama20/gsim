"""Load ``gdsfactory`` when it is first used, not when ``gsim`` is imported.

``pip install gsim`` does not bring a ``gdsfactory``: GDSFactory+ ships its own,
and ``pip install "gsim[upstream]"`` adds the upstream one. ``import gsim``
must work in both cases, so no module imports ``gdsfactory`` at the top level.
Code that needs it calls :func:`import_gdsfactory`, or reads an attribute of
:data:`gf`, which imports the package on first access.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

MISSING_GDSFACTORY_MESSAGE = (
    "gsim needs a gdsfactory: install gsim[upstream], or run it inside "
    "GDSFactory+ which ships its own"
)


def import_gdsfactory() -> ModuleType:
    """Return the ``gdsfactory`` module.

    Raises:
        ImportError: When no ``gdsfactory`` is installed. The import error
            that caused it is chained.
    """
    try:
        import gdsfactory
    except ImportError as error:
        raise ImportError(MISSING_GDSFACTORY_MESSAGE) from error
    return gdsfactory


class _LazyGdsfactory:
    """Stands in for the module ``gdsfactory``; the first attribute read imports it."""

    def __getattr__(self, name: str) -> Any:
        """Read *name* from ``gdsfactory``, importing it on first use."""
        # Only called for names this object lacks. Dunder lookups (copy,
        # pickle, inspect) must not trigger an import.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(import_gdsfactory(), name)

    def __repr__(self) -> str:
        """Name the module this object stands for."""
        return "<lazy gdsfactory>"


gf: Any = _LazyGdsfactory()
"""``gdsfactory``, imported when an attribute is first read."""
