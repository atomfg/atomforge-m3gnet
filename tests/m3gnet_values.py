"""Values from m3gnet itself, outside atomforge, for test_values.py.

Evaluates fixed structures with m3gnet's own ASE calculator
(M3GNetCalculator, with the MP-2021.2.8-EFS potential) and records energy,
forces and, for the fully periodic ones, stress. m3gnet reports stress in
GPa; the calculator is given stress_weight = 1/160.21766208 so that the
recorded stress is in eV/Å^3, ASE's unit. For one strained cell, the stress
is also recorded as a central finite difference of the energy under strain,
which fixes the unit and the sign independently of m3gnet's stress code.
It also records the sha256 of the checkpoint files m3gnet loaded, and the
atomic numbers the model's embedding covers. Everything goes to
m3gnet_values.json, with the structures and versions.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.10 \
        --with m3gnet==0.2.4 --with tensorflow==2.15.1 --with keras==2.15.0 \
        --with ase==3.22.1 \
        python tests/m3gnet_values.py

m3gnet downloads the checkpoint (about 1 MB) into its package directory the
first time it loads.
"""

import hashlib
import json
import os
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.simplefilter("ignore")

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, molecule

HERE = Path(__file__).parent
EV_PER_A3_PER_GPA = 1 / 160.21766208
STRAIN_STEP = 5e-3


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(3)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.positions += rng.normal(0, 0.05, si.positions.shape)
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.positions += rng.normal(0, 0.05, mgo.positions.shape)
    # A strained, non-orthogonal cell.
    mgo.set_cell(
        mgo.cell.array
        @ np.array([[1.02, 0.03, 0.0], [0.0, 0.99, 0.02], [0.0, 0.0, 1.01]]),
        scale_atoms=True,
    )
    water = molecule("H2O")  # no cell, not periodic
    slab = fcc111("Cu", (2, 2, 3), vacuum=6.0)
    slab.pbc = [True, True, False]
    slab.positions += rng.normal(0, 0.05, slab.positions.shape)
    return {"Si-rattled": si, "MgO-strained": mgo, "H2O": water, "Cu111-slab": slab}


def as_dict(atoms: Atoms) -> dict:
    return {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def finite_difference_stress(atoms: Atoms, calc) -> list[float]:
    """(1/V) dE/d(strain), central differences, in Voigt order."""
    volume = atoms.get_volume()
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    stress = []
    for i, j in pairs:
        energies = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[i, j] += sign * STRAIN_STEP / (1 if i == j else 2)
            strain[j, i] += 0 if i == j else sign * STRAIN_STEP / 2
            strained = atoms.copy()
            strained.set_cell(atoms.cell.array @ strain, scale_atoms=True)
            strained.calc = calc
            energies.append(strained.get_potential_energy())
        stress.append((energies[0] - energies[1]) / (2 * STRAIN_STEP) / volume)
    return stress


def main() -> None:
    import m3gnet.models._m3gnet as m3gnet_module
    from m3gnet.models import M3GNet, M3GNetCalculator, Potential

    model = M3GNet.load()
    calc = M3GNetCalculator(
        Potential(model), compute_stress=True, stress_weight=EV_PER_A3_PER_GPA
    )
    checkpoint_dir = Path(m3gnet_module.CWD) / "MP-2021.2.8-EFS"
    if not checkpoint_dir.is_dir():
        checkpoint_dir = Path(m3gnet_module.MODEL_PATHS["MP-2021.2.8-EFS"])
    files = m3gnet_module.MODEL_FILES["MP-2021.2.8-EFS"]

    values = {}
    atoms_by_name = structures()
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        atoms.calc = calc
        entry = {
            "energy": float(atoms.get_potential_energy()),
            "forces": atoms.get_forces().tolist(),
        }
        if all(atoms.pbc):
            entry["stress"] = [float(s) for s in atoms.get_stress(voigt=True)]
        values[name] = entry
    values["MgO-strained"]["stress_finite_difference"] = finite_difference_stress(
        atoms_by_name["MgO-strained"], calc
    )

    record = {
        "versions": {
            "python": sys.version.split()[0],
            "m3gnet": version("m3gnet"),
            "tensorflow": version("tensorflow"),
            "keras": version("keras"),
            "ase": version("ase"),
            "numpy": version("numpy"),
        },
        "checkpoint": {
            "name": "MP-2021.2.8-EFS",
            "source": m3gnet_module.GITHUB_RAW_LINK.format(
                model_name="MP-2021.2.8-EFS", filename="{filename}"
            ),
            "sha256": {
                f: hashlib.sha256((checkpoint_dir / f).read_bytes()).hexdigest()
                for f in files
            },
            "n_atom_types": int(model.n_atom_types),
        },
        "structures": {n: as_dict(a) for n, a in atoms_by_name.items()},
        "values": values,
    }
    target = HERE / "m3gnet_values.json"
    target.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {target}", file=sys.stderr)


if __name__ == "__main__":
    main()
