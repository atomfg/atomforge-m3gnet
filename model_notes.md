# atomforge-m3gnet: model notes

What the plugin's declarations rest on, with the evidence for each. The
user-facing summary is in the [README](README.md).

**Package and pins.** The worker environment has one profile, `tested`:
Python 3.10, `m3gnet==0.2.4` (the last release), `tensorflow==2.15.1`,
`keras==2.15.0` and `ase==3.22.1`, the versions the plugin was first tested
with. m3gnet uses the Keras 2 API through `tf.keras`; TensorFlow 2.16 and
later default to Keras 3, so TensorFlow stays at 2.15, whose wheels cover
CPython 3.9 to 3.11. TensorFlow 2.15 needs numpy below 2. m3gnet is archived
upstream ([materialyzeai/m3gnet](https://github.com/materialyzeai/m3gnet)),
so there is no `latest` profile: no newer release can appear. The plugin
itself allows Python 3.10, so that it installs into this environment as well
as beside atomforge on the host.

**Checkpoint.** `M3GNet.load()` loads `MP-2021.2.8-EFS`, the universal
potential trained on Materials Project relaxations as of 2021-02-08
(energies, forces and stresses; the MPF.2021.2.8 data set). m3gnet 0.2.4 does
not ship the files: on first load it downloads the four files from the
`main` branch of the repository (`GITHUB_RAW_LINK` in
`m3gnet/models/_m3gnet.py`) into its own package directory. The repository is
archived, so `main` no longer moves; `tests/m3gnet_values.json` records the
sha256 of each file, and the values tests would catch a different model.

**Elements.** The atom embedding has 94 rows (`n_atom_types`), atomic numbers
1 to 94, H to Pu. Am and heavier fail inside TensorFlow
(`InvalidArgumentError` in the embedding lookup), so the variant declares
H to Pu and atomforge rejects other elements before the model runs.

**Outputs and units.** Energy in eV and forces in eV/Å from
`Potential.get_efs_tensor`, the route m3gnet's own `M3GNetCalculator` uses.
m3gnet returns stress in GPa as (1/V) dE/d(strain); the executor divides by
160.21766208 to give eV/Å^3 with ASE's sign. `tests/m3gnet_values.json`
checks this against a central finite difference of the energy under strain
(agreement to about 1e-4 eV/Å^3, the float32 noise of the difference). No
per-atom energies or magnetic moments: `get_efs_tensor` does not return them.

**Boundary conditions.** The graph converter respects `pbc`: molecules
without a cell, slabs and bulk all run. Stress is refused unless the
structure is periodic in all three directions, because m3gnet then returns
zeros.

**Physics.** Forces and stress are gradients of the energy (a
`GradientTape` in `get_efs_tensor`), and the model sees distances and
three-body angles only ([Chen and Ong,
2022](https://doi.org/10.1038/s43588-022-00349-3)): conservative, and
invariant under translation and rotation. The contracts check all three.

**Precision.** float32 only: m3gnet's `DataType` offers float32 and float16,
not float64.

**Resources.** CPU only. TensorFlow could use CUDA on Linux, but the
environment does not install its CUDA libraries (`tensorflow[and-cuda]`) and
CUDA has not been run, so it is not declared. The manifest declares no probe, as atomforge's probe is for torch.
