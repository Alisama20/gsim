"""Shared layer classification and GDS-layer extraction helpers.

Used by both ``extractor`` and ``visualization`` modules.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

from gsim._gdsfactory import import_gdsfactory

if TYPE_CHECKING:
    from gdsfactory.technology import LayerLevel

logger = logging.getLogger(__name__)


def _set_active_pdk(pdk: Any) -> None:
    """Make *pdk* the active PDK, even when another one shares its name."""
    pdk_type = getattr(import_gdsfactory(), "Pdk", None)
    if pdk_type is not None and isinstance(pdk, pdk_type):
        pdk.activate(force=True)
    else:
        pdk.activate()


@contextmanager
def selected_pdk(pdk: Any | None) -> Generator[None]:
    """Keep the explicitly selected *pdk* active, then restore the previous one.

    Layer names (``"M3"``) are looked up through the *active* PDK's layer map.
    A caller that selects a PDK by argument must get that PDK's layer map,
    whichever PDK happens to be active. *pdk* is a PDK object or a module with
    a ``PDK``; ``None`` and objects that cannot be activated change nothing.
    """
    target = getattr(pdk, "PDK", pdk)
    if target is None or not callable(getattr(target, "activate", None)):
        yield
        return
    gf = import_gdsfactory()
    try:
        previous = gf.get_active_pdk()
    except ValueError:  # no PDK is active yet
        previous = None
    if previous is target:
        yield
        return
    _set_active_pdk(target)
    try:
        yield
    finally:
        if previous is not None:
            _set_active_pdk(previous)


def _tuple_from_layer_string(layer: str) -> tuple[int, int] | None:
    """Resolve a layer written as ``"layer/datatype"`` or as a layer name.

    gdsf layer levels refer to their layer by name (``LogicalLayer.layer`` is
    ``"M3"``), not by a GDS pair, so a name is looked up through the active
    PDK's layer map (see :func:`selected_pdk` for an explicitly chosen PDK).
    Returns ``None`` when the string is neither form.
    """
    if "/" in layer:
        parts = layer.split("/")
        try:
            return (int(parts[0]), int(parts[1]))
        except (ValueError, IndexError):
            return None
    gf = import_gdsfactory()  # a missing gdsfactory is an error, not an unknown name
    try:
        pair = tuple(gf.get_layer_tuple(layer))
    except Exception:
        return None
    if len(pair) == 2 and all(isinstance(v, int) for v in pair):
        return (int(pair[0]), int(pair[1]))
    return None


def _layer_name(layer: Any) -> str | None:
    """Return the layer name held by *layer* (a str or ``.layer`` str), if any."""
    if isinstance(layer, str):
        return layer
    inner = getattr(layer, "layer", None)
    return inner if isinstance(inner, str) else None


def _tuple_from_layer_expression(layer: Any) -> tuple[int, int] | None:
    """Recursively extract a concrete ``(layer, datatype)`` from an expression.

    gdsfactory represents derived layers as objects with ``layer1``/``layer2``
    operands (and sometimes a nested ``layer`` attribute).  Resolve the first
    concrete leaf so metadata (drawn flags, source matching) remains stable even
    when the boolean expression itself has no single GDS tuple.
    """
    if isinstance(layer, str):
        return _tuple_from_layer_string(layer)

    if isinstance(layer, tuple) and len(layer) == 2:
        return (int(layer[0]), int(layer[1]))

    # LayerMap enums can subclass int (so their numeric value is a map index,
    # not the GDS layer), but expose the real pair via layer/datatype.
    inner_layer = getattr(layer, "layer", None)
    inner_datatype = getattr(layer, "datatype", None)
    if isinstance(inner_layer, int) and isinstance(inner_datatype, int):
        return (int(inner_layer), int(inner_datatype))

    if isinstance(layer, int) and not isinstance(layer, bool):
        return (int(layer), 0)

    nested = getattr(layer, "layer", None)
    if nested is not None and nested is not layer:
        result = _tuple_from_layer_expression(nested)
        if result is not None:
            return result

    for attribute in ("layer1", "layer2"):
        operand = getattr(layer, attribute, None)
        if operand is not None:
            result = _tuple_from_layer_expression(operand)
            if result is not None:
                return result

    value = getattr(layer, "value", None)
    if value is not None and value is not layer:
        return _tuple_from_layer_expression(value)

    return None


def has_boolean_layer(layer_level: LayerLevel) -> bool:
    """Return True when the level's ``layer`` is a boolean expression.

    gdsfactory's ``DerivedLayer`` (e.g. ``(WG - DEEP_ETCH) - SHALLOW_ETCH``)
    has two operands; a plain ``LogicalLayer``, a tuple or an integer does not.
    The level's geometry is then the evaluated region, not the polygons of one
    GDS layer.
    """
    layer = getattr(layer_level, "layer", None)
    return hasattr(layer, "layer1") and hasattr(layer, "layer2")


def get_gds_layer_tuple(layer_level: LayerLevel) -> tuple[int, int] | None:
    """Extract GDS layer tuple (layer, datatype) from a gdsfactory LayerLevel.

    Returns ``None`` when the layer cannot be parsed (callers decide fallback).

    When the primary ``layer`` is a ``DerivedLayer`` (e.g. ``WG - GRA`` in
    cspdk), falls back to a concrete leaf of the boolean expression and then to
    ``derived_layer``, which typically holds the simple GDS layer used for
    polygon extraction.
    """
    layer: Any = layer_level.layer

    if isinstance(layer, tuple):
        return (int(layer[0]), int(layer[1]))

    if isinstance(layer, int):
        return (int(layer), 0)

    name = _layer_name(layer)
    if name is not None:
        named = _tuple_from_layer_string(name)
        if named is not None:
            return named

    if hasattr(layer, "layer"):
        inner = layer.layer
        if isinstance(inner, tuple) and len(inner) == 2:
            return (int(inner[0]), int(inner[1]))
        if hasattr(inner, "layer") and hasattr(inner, "datatype"):
            return (int(inner.layer), int(inner.datatype))  # ty: ignore[invalid-argument-type]
        # LayerMap enums can expose the concrete GDS pair through iteration even
        # though ``int(enum)`` returns an unrelated map index (e.g. Cornerstone
        # WG is enum value 5 but GDS (3, 0)).
        try:
            # A str would iterate into its characters ("M3" -> ("M", "3")).
            pair = None if isinstance(inner, str) else tuple(inner)
        except TypeError:
            pair = None
        if pair is not None and len(pair) == 2:
            return (int(pair[0]), int(pair[1]))
        if isinstance(inner, int):
            datatype = getattr(layer, "datatype", 0)
            return (int(inner), int(datatype) if datatype else 0)
        if hasattr(inner, "layer"):
            innermost = inner.layer
            if isinstance(innermost, int):
                datatype = getattr(inner, "datatype", 0)
                return (int(innermost), int(datatype) if datatype else 0)

    if hasattr(layer, "layer") and hasattr(layer, "datatype"):
        return (int(layer.layer), int(layer.datatype))  # ty: ignore[invalid-argument-type]

    if hasattr(layer, "value"):
        if isinstance(layer.value, tuple):
            return (int(layer.value[0]), int(layer.value[1]))  # ty: ignore[invalid-argument-type]
        if isinstance(layer.value, int):
            return (int(layer.value), 0)

    if isinstance(layer, str):
        if "/" in layer:
            parts = layer.split("/")
            return (int(parts[0]), int(parts[1]))
        return None

    try:
        return (int(layer), 0)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError):
        pass

    # Fallback: DerivedLayer (e.g. cspdk core = WG - GRA).  The declared
    # derived_layer is the authoritative concrete mask for the level (core ->
    # WG, grating -> GRA), which also keeps ports unambiguous when two derived
    # levels share boolean operands.
    derived = getattr(layer_level, "derived_layer", None)
    if derived is not None and derived is not layer:
        result = _tuple_from_layer_expression(derived)
        if result is not None:
            return result

    result = _tuple_from_layer_expression(layer)
    if result is not None:
        return result

    logger.warning("Could not parse layer %s", layer)
    return None


_WIDTH_TO_Z_IN_REPR = re.compile(
    r"\bwidth_to_z\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*[,)]"
)


def _recovered_width_to_z(level: Any) -> float | None:
    """Read ``width_to_z`` from a level that has no attribute for it.

    gdsf's builtin ``LayerLevel`` accepts ``width_to_z`` in its constructor
    but has no getter. The value may still be held by the level's dictionary
    form (``to_dict``/``model_dump``/``dict``) or its ``repr``. Returns
    ``None`` when no representation has it.
    """
    for method in ("to_dict", "model_dump", "dict"):
        reader = getattr(level, method, None)
        if not callable(reader):
            continue
        try:
            data = reader()
        except Exception:
            continue
        if isinstance(data, Mapping) and data.get("width_to_z") is not None:
            try:
                return float(data["width_to_z"])
            except (TypeError, ValueError):
                continue
    try:
        match = _WIDTH_TO_Z_IN_REPR.search(repr(level))
    except Exception:
        return None
    return float(match.group(1)) if match else None


def level_width_to_z(level: Any) -> float:
    """Return ``LayerLevel.width_to_z`` of *level*.

    gdsfactory's ``LayerLevel`` always has it. gdsf's builtin ``LayerLevel``
    accepts ``width_to_z`` in its constructor but has no getter, so the value
    is recovered from the level's dictionary form or ``repr``.

    ``width_to_z`` positions the drawn outline along a sloped sidewall. A
    vertical profile (``sidewall_angle == 0``) does not depend on it, so a
    level whose value cannot be read counts as ``0.0`` then.

    Raises:
        ValueError: When the value cannot be read and the sidewall is not
            vertical. Using ``0.0`` would shift the extruded solid.
    """
    if hasattr(level, "width_to_z"):
        return float(level.width_to_z or 0.0)
    recovered = _recovered_width_to_z(level)
    if recovered is not None:
        return recovered
    if float(getattr(level, "sidewall_angle", 0.0) or 0.0) != 0.0:
        label = repr(getattr(level, "name", None) or level)
        raise ValueError(
            f"Layer level {label} has a sidewall angle of "
            f"{level.sidewall_angle} degrees, but this gdsfactory does not expose "
            "its width_to_z, which places the drawn outline along the sloped "
            "sidewall. Use a vertical sidewall (sidewall_angle=0), or a "
            "LayerLevel that exposes width_to_z."
        )
    return 0.0


def level_bias(level: Any) -> Any:
    """Return ``LayerLevel.bias``, ``None`` when the level has no such field."""
    return getattr(level, "bias", None)


def level_z_to_bias(level: Any) -> Any:
    """Return ``LayerLevel.z_to_bias``, ``None`` when the level has no such field."""
    return getattr(level, "z_to_bias", None)


def classify_layer_type(
    layer_name: str,
    material: str | None = None,
) -> Literal["conductor", "via", "dielectric", "substrate"]:
    """Classify a layer as conductor, via, dielectric, or substrate.

    When *material* is provided, the materials DB is consulted for additional
    classification hints (conductor vs dielectric).  When ``None``, only
    name-based heuristics are used.
    """
    name_lower = layer_name.lower()

    if "via" in name_lower or "cont" in name_lower or name_lower == "vmim":
        return "via"

    if any(
        m in name_lower for m in ["metal", "topmetal", "m1", "m2", "m3", "m4", "m5"]
    ):
        return "conductor"

    if "substrate" in name_lower or name_lower == "sub":
        return "substrate"

    # Material-based lookup (only when caller supplies material)
    if material is not None:
        from gsim.common.stack.materials import get_material_properties

        props = get_material_properties(material)
        if props:
            cond = props.conductivity
            if isinstance(cond, list):
                cond = cond[0]
            if cond is not None and cond >= 1e4:
                return "conductor"
            if cond is not None and cond > 0 and "substrate" in name_lower:
                return "substrate"

        material_lower = material.lower()
        if material_lower in [
            "aluminum",
            "copper",
            "tungsten",
            "gold",
            "al",
            "cu",
            "w",
        ]:
            return "conductor"

    if "poly" in name_lower or "active" in name_lower:
        return "conductor"

    return "dielectric"
