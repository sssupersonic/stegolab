"""Dataset helpers.

The cloud runtime only needs image I/O helpers. Training-only dataset exports are
imported lazily so the public-release backend does not require torchvision/Pillow
just to start up.
"""

from .image_io import list_image_files, read_image, write_image

__all__ = ["list_image_files", "read_image", "write_image"]

try:
    from .color_dataset import ExportedColorSample, export_cifar10_subset, export_picsum_subset
except Exception:  # pragma: no cover - optional in lightweight runtime builds
    ExportedColorSample = None

    def _missing_training_dependency(*_args, **_kwargs):
        raise RuntimeError(
            "color dataset export helpers require optional training dependencies "
            "(for example torchvision and Pillow) that are not installed in this runtime"
        )

    export_cifar10_subset = _missing_training_dependency
    export_picsum_subset = _missing_training_dependency
else:
    __all__.extend(
        [
            "ExportedColorSample",
            "export_cifar10_subset",
            "export_picsum_subset",
        ]
    )
