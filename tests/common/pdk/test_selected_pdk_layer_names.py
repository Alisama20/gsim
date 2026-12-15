"""A named layer resolves through the PDK the caller selected, not the active one.

Layer names (``"WG"``) are looked up through the active PDK's layer map. Two
PDKs may map one name to different GDS layers, so choosing PDK B while A is
active must read B's map, and A must be active again afterwards.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass

import gdsfactory as gf
import pytest
from gdsfactory.technology import LayerLevel, LayerMap, LayerStack, LogicalLayer

from gsim.common.pdk import resolve_layer_stack, resolve_passive_pcell
from gsim.common.stack import extract_from_pdk
from gsim.common.stack._layer_utils import get_gds_layer_tuple, selected_pdk

LAYER_IN_A = (11, 0)
LAYER_IN_B = (12, 0)

_SERIAL = itertools.count()


def _layer_map(gds: tuple[int, int]) -> type[LayerMap]:
    """A layer map that names ``"WG"``, created when the test needs it.

    A layer map fixes the layout index of each of its layers when it is
    created, and that layout is shared by every PDK of the session. Built at
    import time, the index of an empty layer can be freed and handed to another
    layer by whichever test ran before (activating a PDK may drop empty layers
    of the one it replaces), and then ``"WG"`` resolves to the wrong pair. A
    map made inside the test starts from the layout state that test sees.
    """

    class Layers(LayerMap):
        WG = gds

    return Layers


def _pdk(name: str, layers: type[LayerMap], material: str = "aluminum") -> gf.Pdk:
    stack = LayerStack(
        layers={
            "metal1": LayerLevel(
                layer=LogicalLayer(layer="WG"),
                thickness=0.5,
                zmin=0.0,
                material=material,
                info={"layer_type": "conductor"},
            )
        }
    )
    return gf.Pdk(name=name, layers=layers, layer_stack=stack)


@dataclass(frozen=True)
class Pdks:
    """Two PDKs that name ``"WG"`` differently, built for one test."""

    a: gf.Pdk
    b: gf.Pdk
    layers_a: type[LayerMap]
    layers_b: type[LayerMap]
    serial: int
    pins: gf.Component  # keeps both layers drawn on for the test's lifetime

    def b_with(self, material: str) -> gf.Pdk:
        """A PDK on B's layer map whose one level has *material*."""
        return _pdk(f"selected_pdk_b_{material}_{self.serial}", self.layers_b, material)


@pytest.fixture
def pdks() -> Iterator[Pdks]:
    """PDK A (active) and PDK B (selected by the caller), then the old state.

    Each test gets its own PDKs and layer maps with names no other test uses.
    Both maps are pinned with a drawn polygon: an empty layer is the only kind
    a PDK switch may delete, so a pinned one keeps its layout index while the
    test moves between A and B.
    """
    previous = gf.get_active_pdk()
    serial = next(_SERIAL)
    layers_a = _layer_map(LAYER_IN_A)
    layers_b = _layer_map(LAYER_IN_B)
    pins = gf.Component()
    for layers in (layers_a, layers_b):
        pins.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=layers.WG)
    built = Pdks(
        a=_pdk(f"selected_pdk_a_{serial}", layers_a),
        b=_pdk(f"selected_pdk_b_{serial}", layers_b),
        layers_a=layers_a,
        layers_b=layers_b,
        serial=serial,
        pins=pins,
    )
    built.a.activate(force=True)
    try:
        yield built
    finally:
        previous.activate(force=True)


def test_the_premise_the_two_pdks_map_one_name_differently(pdks):
    assert tuple(gf.get_layer_tuple("WG")) == LAYER_IN_A
    pdks.b.activate(force=True)
    assert tuple(gf.get_layer_tuple("WG")) == LAYER_IN_B


def test_selected_pdk_reads_the_selected_layer_map_and_restores_the_active_one(pdks):
    pdk_a, pdk_b = pdks.a, pdks.b
    assert pdk_b.layer_stack is not None
    level = pdk_b.layer_stack.layers["metal1"]

    with selected_pdk(pdk_b):
        assert gf.get_active_pdk() is pdk_b
        assert get_gds_layer_tuple(level) == LAYER_IN_B

    assert gf.get_active_pdk() is pdk_a
    assert get_gds_layer_tuple(level) == LAYER_IN_A


def test_selected_pdk_restores_the_active_pdk_when_the_body_raises(pdks):
    pdk_a, pdk_b = pdks.a, pdks.b

    with pytest.raises(RuntimeError, match="boom"), selected_pdk(pdk_b):
        raise RuntimeError("boom")

    assert gf.get_active_pdk() is pdk_a


def test_selected_pdk_keeps_the_active_pdk_when_nothing_is_selected(pdks):
    with selected_pdk(None):
        assert gf.get_active_pdk() is pdks.a

    assert gf.get_active_pdk() is pdks.a


def test_resolve_layer_stack_uses_the_selected_pdks_layer_names(pdks):
    pdk_a, pdk_b = pdks.a, pdks.b

    resolved = resolve_layer_stack(pdk=pdk_b)

    assert resolved.layers["metal1"].gds_layer == LAYER_IN_B
    assert gf.get_active_pdk() is pdk_a


@pytest.mark.usefixtures("pdks")
def test_resolve_layer_stack_without_a_pdk_uses_the_active_one():
    resolved = resolve_layer_stack()

    assert resolved.layers["metal1"].gds_layer == LAYER_IN_A


def test_extract_from_pdk_uses_the_selected_pdks_layer_names(pdks):
    stack = extract_from_pdk(pdks.b)

    assert [layer.gds_layer for layer in stack.layers.values()] == [LAYER_IN_B]
    assert gf.get_active_pdk() is pdks.a


def _component_on(pdk: gf.Pdk) -> gf.Component:
    """A 2 x 1 um rectangle on whatever layer *pdk* calls ``"WG"``."""
    previous = gf.get_active_pdk()
    pdk.activate(force=True)
    try:
        layer = gf.get_layer("WG")
    finally:
        previous.activate(force=True)
    component = gf.Component()
    component.add_polygon([(0, 0), (2, 0), (2, 1), (0, 1)], layer=layer)
    return component


def test_resolve_passive_pcell_finds_geometry_through_the_selected_pdk(pdks):
    pdk_b = pdks.b_with("SiO2")

    resolved = resolve_passive_pcell(_component_on(pdk_b), pdk=pdk_b)

    assert resolved.layers["metal1"].geometry.area == pytest.approx(2.0)
    assert gf.get_active_pdk() is pdks.a


def test_resolve_passive_pcell_restores_the_active_pdk_on_failure(pdks):
    pdk_b = pdks.b_with("SiO2")

    # Geometry only on A's layer: B's "WG" finds none, so resolution fails.
    with pytest.raises(ValueError, match="no geometry"):
        resolve_passive_pcell(_component_on(pdks.a), pdk=pdk_b)

    assert gf.get_active_pdk() is pdks.a
