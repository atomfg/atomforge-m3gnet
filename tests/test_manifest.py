from pathlib import Path
import sys

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import (
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelManifestCase,
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelRegistryContract,
    ModelSinglePointRuntimeContract,
    ModelSpecContract,
)

PLUGIN_SRC = Path(__file__).resolve().parents[1] / "src"
PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

if str(PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SRC))

from atomforge_m3gnet.manifest import m3gnet_manifest  # noqa: E402

RUNTIME_RESOURCES = ExecutionResources(accelerator="cpu", precision="f32")


def m3gnet_spec_factory(model_cls):
    return model_cls()


class TestM3GNetManifest(
    ModelManifestContract,
    ModelManifestSymbolContract,
    ModelSpecContract,
    ModelRegistryContract,
    ModelEnvironmentContract,
    ModelEnvironmentResolutionContract,
    ModelSinglePointRuntimeContract,
):
    manifest_case = ModelManifestCase(
        manifest=m3gnet_manifest,
        entry_point_name="m3gnet",
        entry_point_package="atomforge-m3gnet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_m3gnet.manifest:m3gnet_manifest",
        model_spec_factory=m3gnet_spec_factory,
        runtime_exec_resources=RUNTIME_RESOURCES,
    )
