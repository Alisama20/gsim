"""``pip install gsim`` (no ``upstream`` extra) must import without a gdsfactory.

GDSFactory+ ships its own ``gdsfactory``, and the standalone install adds the
upstream one with ``gsim[upstream]``. A plain install has neither, so ``import
gsim`` may not need it; the first call that does need it says how to get one.
Each case runs in a fresh interpreter whose import system refuses
``gdsfactory``, ``kfactory`` and ``gdsfactoryplus``.
"""

import subprocess
import sys
from textwrap import dedent

import pytest

MESSAGE = (
    "gsim needs a gdsfactory: install gsim[upstream], or run it inside "
    "GDSFactory+ which ships its own"
)

HIDE_GDSFACTORY = dedent(
    """
    import importlib.abc
    import sys

    BLOCKED = {"gdsfactory", "kfactory", "gdsfactoryplus"}


    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(
                    f"No module named {fullname!r}", name=fullname
                )
            return None


    sys.meta_path.insert(0, Blocker())


    def loaded_blocked():
        return sorted(n for n in sys.modules if n.split(".")[0] in BLOCKED)
    """
)


def run_without_gdsfactory(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed interpreter and local test code.
        [sys.executable, "-c", HIDE_GDSFACTORY + dedent(body)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_hiding_blocks_a_real_import():
    # The premise: without it the cases below would pass for the wrong reason.
    result = run_without_gdsfactory(
        """
        try:
            import gdsfactory
        except ModuleNotFoundError:
            print("blocked")
        """
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "blocked"


def test_gsim_and_its_public_subpackages_import_without_gdsfactory():
    result = run_without_gdsfactory(
        """
        import gsim
        import gsim.common.pdk
        import gsim.common.stack
        import gsim.fdtd
        import gsim.palace

        assert gsim.fdtd.Simulation is not None
        assert loaded_blocked() == [], loaded_blocked()
        print("imported")
        """
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"


@pytest.mark.parametrize(
    "call",
    [
        "gsim.common.stack.get_stack()",
        "gsim.common.pdk.resolve_passive_pcell(object())",
        "get_gds_layer_tuple(SimpleNamespace(layer='WG'))",
    ],
    ids=["get_stack", "resolve_passive_pcell", "layer_name"],
)
def test_the_first_use_that_needs_gdsfactory_says_how_to_get_one(call):
    result = run_without_gdsfactory(
        f"""
        from types import SimpleNamespace

        import gsim
        import gsim.common.pdk
        import gsim.common.stack
        from gsim.common.stack._layer_utils import get_gds_layer_tuple

        try:
            {call}
        except ImportError as error:
            assert str(error) == {MESSAGE!r}, str(error)
            assert loaded_blocked() == [], loaded_blocked()
            print("hinted")
        else:
            raise SystemExit("no ImportError")
        """
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "hinted"
