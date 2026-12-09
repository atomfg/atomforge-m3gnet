from atomforge_core.elements import SYMBOLS
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "m3gnet"

M3GNetSupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

# m3gnet runs in float32 (its DataType offers float32 and float16 only).
M3GNetResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu"],
    precision={"cpu": ["f32"]},
)

M3GNetMetadata = ModelMetadata(
    id=model_kind,
    name="M3GNet",
    method_family="mlip",
    references=(
        Reference(
            label="GitHub Repository",
            url="https://github.com/materialyzeai/m3gnet",
            kind="repo",
        ),
        Reference(
            label="Paper",
            url="https://doi.org/10.1038/s43588-022-00349-3",
            kind="paper",
        ),
    ),
)

# The universal potential m3gnet 0.2.4 loads by default. m3gnet downloads it
# on first load from its (archived) repository; the file hashes are in
# tests/m3gnet_values.json.
CHECKPOINT = (
    "https://github.com/materialyzeai/m3gnet/tree/main/pretrained/MP-2021.2.8-EFS"
)

# The model's atom embedding has 94 rows: atomic numbers 1-94 (H to Pu).
ELEMENTS = frozenset(SYMBOLS[1:95])


def m3gnet_variant_info(spec) -> VariantInfo:
    return VariantInfo(
        description=(
            "The MP-2021.2.8-EFS universal potential, trained on Materials "
            "Project relaxations (energies, forces, stresses)."
        ),
        training_data=("MPF.2021.2.8",),
        level_of_theory="PBE/PBE+U",
        checkpoint=CHECKPOINT,
        elements=ELEMENTS,
    )


REQUIREMENTS = [
    "m3gnet==0.2.4",
    "ase==3.22.1",
    "tensorflow==2.15.1",
    "keras==2.15.0",
]
