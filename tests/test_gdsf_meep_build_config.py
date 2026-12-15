"""MEEP ``build_config()`` on a gdsfactory that is not backed by klayout.

A gdsf component has no ``kdb_cell`` and no layer indexes: polygons are read
with ``get_polygons()`` (um) and drawn with ``add_polygon``. The physical-layer
step of ``Simulation.build_config()`` used to read the source mask through
``kfactory`` and insert shapes into a klayout cell, so it failed there. These
tests run the public workflow on the fakes of ``test_gdsf_shapes`` (extended
with a canvas to draw on), with the component class that ``gf.Component()``
returns replaced by the same fake, as it is in gdsf.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import gdsfactory as gf
import klayout.db as kdb
import pytest

from gsim.common.layout_access import add_polygons, polygons_by_gds
from gsim.common.stack import Layer, LayerStack, get_stack
from gsim.meep import Simulation
from gsim.meep.physical_layers import materialize_physical_layers
from tests.test_gdsf_shapes import FakeComponent, FakePort

WG = (1, 0)
STRIP = [(0.0, -0.25), (10.0, -0.25), (10.0, 0.25), (0.0, 0.25)]  # 5 um2


@dataclass
class FakeMeepComponent(FakeComponent):
    """A gdsf-like component that can also be drawn on and measured."""

    polygons: dict = field(default_factory=dict)  # empty, unlike its base

    def add_polygon(self, points, layer) -> None:
        self.polygons.setdefault(tuple(layer), []).append(
            [(float(x), float(y)) for x, y in points]
        )

    def add_ports(self, ports) -> None:
        self.ports.extend(ports)

    def dbbox(self) -> SimpleNamespace:
        points = [pt for shapes in self.polygons.values() for s in shapes for pt in s]
        xs, ys = [x for x, _ in points], [y for _, y in points]
        return SimpleNamespace(left=min(xs), bottom=min(ys), right=max(xs), top=max(ys))


def _strip() -> FakeMeepComponent:
    return FakeMeepComponent(
        polygons={WG: [list(STRIP)]},
        ports=[
            FakePort("o1", (0.0, 0.0), 0.5, 180.0, layer=WG),
            FakePort("o2", (10.0, 0.0), 0.5, 0.0, layer=WG),
        ],
    )


def _custom_stack() -> LayerStack:
    """A stack that did not come from the active PDK: read by GDS tuple."""
    return LayerStack(
        pdk_name="gdsf_test",
        layers={
            "core": Layer(
                name="core",
                gds_layer=WG,
                zmin=0.0,
                zmax=0.22,
                thickness=0.22,
                material="si",
                layer_type="dielectric",
            )
        },
        dielectrics=[{"name": "clad", "zmin": 0.0, "zmax": 3.0, "material": "sio2"}],
    )


@pytest.fixture
def gdsf_like(monkeypatch: pytest.MonkeyPatch) -> None:
    """``gf.Component()`` and ``extend_ports`` as a gdsf-like package has them."""
    monkeypatch.setattr(gf, "Component", FakeMeepComponent)
    # The extension of an optical port is gdsf's own job; the ports of the
    # fake already sit on the strip's ends.
    monkeypatch.setattr(gf.components, "extend_ports", lambda component, **_: component)


def _simulation(component: FakeMeepComponent, stack: LayerStack) -> Simulation:
    simulation = Simulation()
    simulation.geometry(component=component, stack=stack)
    simulation.materials = {"si": 12.0, "sio2": 2.1}
    simulation.source(port="o1", wavelength=1.31, wavelength_span=0.01)
    simulation.monitors = ["o1", "o2"]
    simulation.solver(mode="2d", z_cut=0.11)
    return simulation


def _drawn_area_um2(component: FakeMeepComponent, layer: tuple[int, int]) -> float:
    region = kdb.Region(polygons_by_gds(component)[layer])
    return region.area() * component.kcl.dbu**2


@pytest.mark.usefixtures("gdsf_like")
def test_build_config_reads_the_mask_of_a_component_without_a_klayout_cell():
    component = _strip()
    assert not hasattr(component, "kdb_cell")

    result = _simulation(component, _custom_stack()).build_config()

    (entry,) = result.config.layer_stack
    target = tuple(entry.gds_layer)
    assert target != WG  # drawn on a simulation-only tuple
    assert _drawn_area_um2(result.component, target) == pytest.approx(5.0)
    assert WG not in polygons_by_gds(result.component)
    assert [port.name for port in result.component.ports] == ["o1", "o2"]
    assert [port.name for port in result.config.ports] == ["o1", "o2"]
    assert result.original_component is component


@pytest.mark.usefixtures("gdsf_like")
def test_build_config_evaluates_the_active_pdk_stack_without_a_klayout_cell():
    gf.gpdk.PDK.activate()
    stack = get_stack()
    component = _strip()

    result = _simulation(component, stack).build_config()

    entries = {
        entry.layer_name: tuple(entry.gds_layer) for entry in result.config.layer_stack
    }
    assert _drawn_area_um2(result.component, entries["core"]) == pytest.approx(5.0)
    # The strip is drawn on WG only; no other level gets geometry
    assert set(polygons_by_gds(result.component)) == {entries["core"]}


@pytest.mark.usefixtures("gdsf_like")
def test_explicit_bounds_are_checked_against_the_materialized_polygons():
    wide = _simulation(_strip(), _custom_stack())
    wide.domain(x_bounds=(-1.0, 11.0), y_bounds=(-1.0, 1.0))
    result = wide.build_config()
    assert result.config.domain.y_bounds == (-1.0, 1.0)

    tight = _simulation(_strip(), _custom_stack())
    tight.domain(x_bounds=(-1.0, 11.0), y_bounds=(-0.1, 0.1))
    with pytest.raises(ValueError, match="simulated physical geometry"):
        tight.build_config()


@pytest.mark.usefixtures("gdsf_like")
def test_materialized_layers_avoid_the_tuples_the_component_draws_on():
    component = _strip()
    component.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(65_535, 0))

    export = materialize_physical_layers(component, _custom_stack())

    assert export.layer_map["core"] == (65_534, 0)
    assert export.stack.layers["core"].gds_layer == (65_534, 0)


def test_add_polygons_draws_a_polygon_with_a_hole_as_one_ring():
    outer = kdb.Region(kdb.Box(0, 0, 4000, 4000))
    ring = outer - kdb.Region(kdb.Box(1000, 1000, 3000, 3000))
    canvas = FakeMeepComponent(polygons={})

    add_polygons(canvas, (7, 0), ring.each(), dbu=0.001)

    drawn = kdb.Region(polygons_by_gds(canvas)[(7, 0)])
    assert (drawn ^ ring).is_empty()
