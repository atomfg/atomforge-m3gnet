# atomforge-m3gnet

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[M3GNet](https://github.com/materialyzeai/m3gnet) universal interatomic
potential (MP-2021.2.8-EFS), which runs on TensorFlow through `m3gnet`.

```python
from atomforge_m3gnet import M3GNet

model = M3GNet()
```

Model kind: `m3gnet`, with one variant: the MP-2021.2.8-EFS potential,
for elements H to Pu.

Properties:

- energy
- forces
- stress (structures periodic in all three directions)

Resources:

- cpu: f32

## Spec

| Field | Values | Default |
|---|---|---|
| `environment_profile` | `"tested"` | `"tested"` |

## Layout

```
src/atomforge_m3gnet/
├── spec.py          # the M3GNet spec (host)
├── definitions.py   # properties, resources, metadata, variant info, pins (host)
├── environment.py   # the worker environment: Python 3.10, TensorFlow 2.15 (host)
├── executor.py      # runs the model; the only module that imports m3gnet (worker)
└── manifest.py      # the manifest of kind "m3gnet"
```

## Run the tests

```bash
uv run pytest                            # wiring
uv run pytest --atomforge-environment    # + the worker environment resolves
uv run pytest --atomforge-runtime        # + runs the model
```

m3gnet downloads its checkpoint (about 1 MB) into its own package directory
in the worker environment on first load.

To regenerate `tests/m3gnet_values.json` (only after changing the pins):

```bash
uv run --isolated --no-project --python 3.10 \
    --with m3gnet==0.2.4 --with tensorflow==2.15.1 --with keras==2.15.0 \
    --with ase==3.22.1 \
    python tests/m3gnet_values.py
```

## Model notes

The [model notes](https://github.com/atomfg/atomforge-m3gnet/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
checkpoint, elements, outputs and units, physics, precision and resources.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and m3gnet downloads the weights, each under its own terms.

- Code and weights: m3gnet and its pretrained potential, BSD-3-Clause
  ([LICENSE](https://github.com/materialyzeai/m3gnet/blob/main/LICENSE)).

m3gnet is archived upstream and no longer maintained; its authors recommend
its successor, [MatGL](https://github.com/materialsvirtuallab/matgl).
