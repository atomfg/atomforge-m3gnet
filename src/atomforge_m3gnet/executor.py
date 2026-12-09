from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_m3gnet.spec import M3GNet

# m3gnet returns stress in GPa (Potential.get_efs_tensor); atomforge's unit is
# eV/Å^3. The sign is ASE's: (1/V) dE/d(strain).
EV_PER_A3_PER_GPA = 1 / 160.21766208


class M3GNetExecutor(ModelExecutor[M3GNet]):
    def __init__(self, spec: M3GNet, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        from m3gnet.models import M3GNet, Potential

        self.potential = Potential(M3GNet.load())

    def convert_structure(self, structure: StructureData):
        from ase import Atoms

        return Atoms(**structure.to_ase_dict())

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np

        want_stress = Property.STRESS in properties
        if want_stress and not all(structure.pbc):
            # m3gnet returns zeros for a structure that is not periodic in
            # every direction.
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )

        atoms = self.convert_structure(structure)
        graph = self.potential.graph_converter(atoms, None)
        graph_list = graph.as_tf().as_list()
        results = self.potential.get_efs_tensor(
            graph_list, include_stresses=want_stress
        )

        # ModelResult holds a float energy and float64 arrays whatever dtype
        # the model ran in; np.array copies, so the result owns its memory.
        energy = float(results[0].numpy().ravel()[0])
        forces = np.array(results[1].numpy(), dtype=np.float64)
        stress = None
        if want_stress:
            stress = (
                np.array(results[2].numpy()[0], dtype=np.float64) * EV_PER_A3_PER_GPA
            )
        return ModelResult(energy=energy, forces=forces, stress=stress)
