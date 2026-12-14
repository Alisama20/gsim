"""``width_to_z`` of a layer level survives resolution, or resolution says why not.

Upstream gdsfactory's ``LayerLevel`` has the field. gdsf's builtin ``LayerLevel``
takes ``width_to_z`` in its constructor and has no getter, so gsim used to read
``0.0`` for every level there. On a sloped sidewall that moves the extruded
solid, so a value that cannot be read must not be invented.

The fakes below copy the gdsf properties: no ``width_to_z`` attribute, with the
value in the level's dictionary form, in its ``repr`` or nowhere.
"""

from __future__ import annotations

from types import SimpleNamespace

import gdsfactory as gf
import pytest
from gdsfactory.technology import LayerLevel, LogicalLayer

from gsim.common.pdk import resolve_passive_pcell
from gsim.common.stack._layer_utils import level_width_to_z


class LevelWithDictForm:
    """A level without a ``width_to_z`` getter whose ``to_dict`` has the value."""

    zmin: float  # set from the keyword fields

    def __init__(self, width_to_z: float | None, **fields) -> None:
        self._width_to_z = width_to_z
        self.__dict__.update(fields)

    def to_dict(self) -> dict:
        return {"zmin": self.zmin, "width_to_z": self._width_to_z}


class LevelWithReprOnly:
    """A level without a getter or a dictionary form; ``repr`` lists its fields."""

    sidewall_angle: float  # set from the keyword fields

    def __init__(self, width_to_z: float, **fields) -> None:
        self._width_to_z = width_to_z
        self.__dict__.update(fields)

    def __repr__(self) -> str:
        return (
            f"LayerLevel(layer='WG', thickness=0.22, "
            f"sidewall_angle={self.sidewall_angle}, "
            f"width_to_z={self._width_to_z}, mesh_order=3)"
        )


class LevelWithoutValue:
    """A level that does not hold ``width_to_z`` anywhere."""

    def __init__(self, **fields) -> None:
        self.__dict__.update(fields)

    def __repr__(self) -> str:
        return "LayerLevel(layer='WG', thickness=0.22)"


def test_upstream_layer_level_keeps_width_to_z():
    level = LayerLevel(
        layer=(1, 0), thickness=0.22, zmin=0, sidewall_angle=10, width_to_z=0.5
    )

    assert level_width_to_z(level) == 0.5


@pytest.mark.parametrize("sidewall_angle", [0.0, 10.0])
def test_a_value_in_the_dictionary_form_is_recovered(sidewall_angle):
    level = LevelWithDictForm(0.5, zmin=0.0, sidewall_angle=sidewall_angle)

    assert level_width_to_z(level) == 0.5


def test_a_value_in_the_repr_is_recovered():
    level = LevelWithReprOnly(0.25, sidewall_angle=10.0)

    assert level_width_to_z(level) == 0.25


def test_an_unreadable_value_on_a_sloped_sidewall_raises():
    level = LevelWithoutValue(sidewall_angle=10.0, name="core")

    with pytest.raises(ValueError, match=r"'core'.*width_to_z"):
        level_width_to_z(level)


@pytest.mark.parametrize("fields", [{"sidewall_angle": 0.0}, {}])
def test_an_unreadable_value_on_a_vertical_profile_is_zero(fields):
    assert level_width_to_z(LevelWithoutValue(**fields)) == 0.0


def _component() -> gf.Component:
    component = gf.Component()
    component.add_polygon([(0, -0.25), (2, -0.25), (2, 0.25), (0, 0.25)], layer=(1, 0))
    return component


def _pdk_with(level) -> SimpleNamespace:
    return SimpleNamespace(
        name="width_to_z_test",
        layer_stack=SimpleNamespace(layers={"core": level}),
    )


def _fields(level_class, sidewall_angle, **extra):
    return level_class(
        **extra,
        layer=LogicalLayer(layer=(1, 0)),
        derived_layer=None,
        material="SiO2",
        zmin=0.0,
        thickness=0.22,
        sidewall_angle=sidewall_angle,
        mesh_order=3,
        name=None,
        info=None,
    )


def test_resolution_keeps_the_width_to_z_of_a_level_without_a_getter():
    level = _fields(LevelWithDictForm, 10.0, width_to_z=0.5)

    resolved = resolve_passive_pcell(_component(), pdk=_pdk_with(level))

    assert resolved.layers["core"].width_to_z == 0.5
    assert resolved.layers["core"].sidewall_angle == 10.0


def test_resolution_refuses_a_sloped_level_whose_width_to_z_is_unknown():
    level = _fields(LevelWithoutValue, 10.0)

    with pytest.raises(ValueError, match="width_to_z"):
        resolve_passive_pcell(_component(), pdk=_pdk_with(level))


def test_resolution_of_a_vertical_level_without_width_to_z_is_unchanged():
    level = _fields(LevelWithoutValue, 0.0)

    resolved = resolve_passive_pcell(_component(), pdk=_pdk_with(level))

    assert resolved.layers["core"].width_to_z == 0.0
