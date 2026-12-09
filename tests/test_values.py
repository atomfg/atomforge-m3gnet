"""atomforge's M3GNet against m3gnet's own, computed outside atomforge by
m3gnet_values.py: the elements the model covers, the stress convention, and
the numbers for a few structures.

    uv run pytest tests/test_values.py
    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.elements import symbol
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_m3gnet.definitions import m3gnet_variant_info
from atomforge_m3gnet.spec import M3GNet

VALUES = json.loads((Path(__file__).parent / "m3gnet_values.json").read_text())
CPU = ExecutionResources(accelerator="cpu", precision="f32", strict=True)

# Same model, same float32 route (the plugin calls Potential.get_efs_tensor,
# as M3GNetCalculator does): what remains is summation order.
ENERGY_PER_ATOM = 1e-5
FORCES = 1e-4
STRESS = 1e-6


def test_the_declared_elements_are_the_rows_of_the_atom_embedding():
    n_atom_types = VALUES["checkpoint"]["n_atom_types"]
    elements = m3gnet_variant_info(M3GNet()).elements

    assert elements == frozenset(symbol(z) for z in range(1, n_atom_types + 1))


def test_the_recorded_stress_is_the_strain_derivative_of_the_energy():
    """The recording's stress (m3gnet's GPa times 1/160.2) equals a finite
    difference of the energy under strain, so unit and sign are ASE's. The
    tolerance is the float32 noise of the finite difference."""
    entry = VALUES["values"]["MgO-strained"]
    np.testing.assert_allclose(
        entry["stress"], entry["stress_finite_difference"], rtol=0, atol=5e-4
    )


def single_point(backend, structure_name: str, properties: set[Property]):
    from atomforge_builtins.task.single_point import SinglePoint

    structure = StructureData(**VALUES["structures"][structure_name])
    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=M3GNet(), exec_resources=CPU)


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("structure", list(VALUES["structures"]))
def test_matches_m3gnet_calculator(atomforge_backend, structure):
    expected = VALUES["values"][structure]
    properties = {Property.ENERGY, Property.FORCES}
    if "stress" in expected:
        properties.add(Property.STRESS)
    result = single_point(atomforge_backend, structure, properties)

    n_atoms = len(result.forces)
    assert abs(result.energy - expected["energy"]) / n_atoms <= ENERGY_PER_ATOM
    np.testing.assert_allclose(result.forces, expected["forces"], rtol=0, atol=FORCES)
    if "stress" in expected:
        np.testing.assert_allclose(
            voigt(result.stress), expected["stress"], rtol=0, atol=STRESS
        )


@pytest.mark.atomforge_runtime
def test_stress_of_a_structure_not_periodic_in_all_directions_is_refused(
    atomforge_backend,
):
    with pytest.raises(Exception, match="periodic"):
        single_point(atomforge_backend, "Cu111-slab", {Property.STRESS})


@pytest.mark.atomforge_runtime
def test_an_element_beyond_plutonium_is_rejected(atomforge_backend):
    from atomforge_builtins.task.single_point import SinglePoint

    americium = StructureData(
        numbers=[95, 8],
        positions=[[0, 0, 0], [0, 0, 1.9]],
        cell=[[8, 0, 0], [0, 8, 0], [0, 0, 8]],
        pbc=[True, True, True],
    )
    task = SinglePoint(structure=americium, properties=frozenset({Property.ENERGY}))
    with pytest.raises(Exception, match="Am"):
        atomforge_backend.execute(task, model=M3GNet(), exec_resources=CPU)
