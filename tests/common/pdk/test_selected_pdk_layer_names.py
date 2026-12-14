"""A named layer resolves through the PDK the caller selected, not the active one.

Layer names (``"WG"``) are looked up through the active PDK's layer map. Two
PDKs may map one name to different GDS layers, so choosing PDK B while A is
active must read B's map, and A must be active again afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator

import gdsfactory as gf
import pytest
from gdsfactory.technology import LayerLevel, LayerMap, LayerStack, LogicalLayer

from gsim.common.pdk import resolve_layer_stack, resolve_passive_pcell
from gsim.common.stack import extract_from_pdk
from gsim.common.stack._layer_utils import get_gds_layer_tuple, selected_pdk

LAYER_IN_A = (11, 0)
LAYER_IN_B = (12, 0)


class LayersA(LayerMap):
    WG = LAYER_IN_A


class LayersB(LayerMap):
    WG = LAYER_IN_B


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


@pytest.fixture
def pdks() -> Iterator[tuple[gf.Pdk, gf.Pdk]]:
    """PDK A (active) and PDK B (selected by the caller), then the old state."""
    previous = gf.get_active_pdk()
    pdk_a = _pdk("selected_pdk_a", LayersA)
    pdk_b = _pdk("selected_pdk_b", LayersB)
    pdk_a.activate(force=True)
    yield pdk_a, pdk_b
    previous.activate(force=True)


def test_the_premise_the_two_pdks_map_one_name_differently(pdks):
    _, pdk_b = pdks

    assert tuple(gf.get_layer_tuple("WG")) == LAYER_IN_A
    pdk_b.activate(force=True)
    assert tuple(gf.get_layer_tuple("WG")) == LAYER_IN_B


def test_selected_pdk_reads_the_selected_layer_map_and_restores_the_active_one(pdks):
    pdk_a, pdk_b = pdks
    assert pdk_b.layer_stack is not None
    level = pdk_b.layer_stack.layers["metal1"]

    with selected_pdk(pdk_b):
        assert gf.get_active_pdk() is pdk_b
        assert get_gds_layer_tuple(level) == LAYER_IN_B

    assert gf.get_active_pdk() is pdk_a
    assert get_gds_layer_tuple(level) == LAYER_IN_A


def test_selected_pdk_restores_the_active_pdk_when_the_body_raises(pdks):
    pdk_a, pdk_b = pdks

    with pytest.raises(RuntimeError, match="boom"), selected_pdk(pdk_b):
        raise RuntimeError("boom")

    assert gf.get_active_pdk() is pdk_a


def test_selected_pdk_keeps_the_active_pdk_when_nothing_is_selected(pdks):
    pdk_a, _ = pdks

    with selected_pdk(None):
        assert gf.get_active_pdk() is pdk_a

    assert gf.get_active_pdk() is pdk_a


def test_resolve_layer_stack_uses_the_selected_pdks_layer_names(pdks):
    pdk_a, pdk_b = pdks

    resolved = resolve_layer_stack(pdk=pdk_b)

    assert resolved.layers["metal1"].gds_layer == LAYER_IN_B
    assert gf.get_active_pdk() is pdk_a


@pytest.mark.usefixtures("pdks")
def test_resolve_layer_stack_without_a_pdk_uses_the_active_one():
    resolved = resolve_layer_stack()

    assert resolved.layers["metal1"].gds_layer == LAYER_IN_A


def test_extract_from_pdk_uses_the_selected_pdks_layer_names(pdks):
    pdk_a, pdk_b = pdks

    stack = extract_from_pdk(pdk_b)

    assert [layer.gds_layer for layer in stack.layers.values()] == [LAYER_IN_B]
    assert gf.get_active_pdk() is pdk_a


def _component_on(layer: LayersA | LayersB) -> gf.Component:
    # Draw on the LayerMap member, not the bare tuple: gdsfactory resolves a
    # LogicalLayer through the enum's layer index, which can differ from the
    # tuple's index once another PDK's cells have been built in the session.
    component = gf.Component()
    component.add_polygon([(0, 0), (2, 0), (2, 1), (0, 1)], layer=layer)
    return component


def test_resolve_passive_pcell_finds_geometry_through_the_selected_pdk(pdks):
    pdk_a, _ = pdks
    pdk_b = _pdk("selected_pdk_b_oxide", LayersB, material="SiO2")

    resolved = resolve_passive_pcell(_component_on(LayersB.WG), pdk=pdk_b)

    assert resolved.layers["metal1"].geometry.area == pytest.approx(2.0)
    assert gf.get_active_pdk() is pdk_a


def test_resolve_passive_pcell_restores_the_active_pdk_on_failure(pdks):
    pdk_a, _ = pdks
    pdk_b = _pdk("selected_pdk_b_oxide", LayersB, material="SiO2")

    # Geometry only on A's layer: B's "WG" finds none, so resolution fails.
    with pytest.raises(ValueError, match="no geometry"):
        resolve_passive_pcell(_component_on(LayersA.WG), pdk=pdk_b)

    assert gf.get_active_pdk() is pdk_a
