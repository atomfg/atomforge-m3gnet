from pathlib import Path

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelManifestCase,
    ModelPhysics,
    ModelPluginContract,
    structures,
)

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

from atomforge_m3gnet.manifest import m3gnet_manifest
from atomforge_m3gnet.spec import M3GNet

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def m3gnet_spec_factory(model_cls):
    return model_cls()


class TestM3GNetManifest(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=m3gnet_manifest,
        entry_point_name="m3gnet",
        entry_point_package="atomforge-m3gnet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_m3gnet.manifest:m3gnet_manifest",
        model_spec_factory=m3gnet_spec_factory,
        runtime_structure=structures.periodic_bulk(),
        runtime_exec_resources=RUNTIME_RESOURCES,
        # Forces and stress are gradients of the energy (a GradientTape in
        # m3gnet's Potential.get_efs_tensor), and the model sees only
        # distances and three-body angles (arXiv:2202.02450). These are the
        # defaults, stated so that a reader sees the claim.
        physics=ModelPhysics(
            conservative_forces=True,
            translation_invariant=True,
            rotation_invariant=True,
        ),
    )


def test_m3gnet_tested_profile_constraints():
    factory = m3gnet_manifest.environment_factory_cls.load_symbol()()
    environment = factory(M3GNet())

    assert environment.python == "==3.10.*"
    assert frozenset(environment.requirements) == frozenset(
        (
            "m3gnet==0.2.4",
            "ase==3.22.1",
            "tensorflow==2.15.1",
            "keras==2.15.0",
        )
    )
