"""Standardize: subtract mean and divide by standard deviation."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from torch import Tensor

from ...data.batch import ImagesBatch
from ...data.batch import SubjectsBatch
from ...data.image import LabelMap
from ..transform import IntensityTransform


class Standardize(IntensityTransform):
    r"""Subtract mean and divide by standard deviation (z-score).

    $$v_{\text{out}} = \frac{v - \mu}{\sigma}$$

    The statistics $\mu$ and $\sigma$ are computed from the (optionally
    masked) voxels and applied to the entire image.

    Args:
        masking_method: Which voxels to include when computing the
            mean and standard deviation. `None` uses all voxels.
            A `str` is interpreted as a key to a
            [`LabelMap`][torchio.LabelMap] in the subject.
            A callable receives the image tensor and returns a boolean
            mask.
        **kwargs: See [`Transform`][torchio.Transform].

    Examples:
        >>> import torchio as tio
        >>> transform = tio.Standardize()
        >>> # Use only brain voxels for statistics
        >>> transform = tio.Standardize(masking_method="brain")
        >>> # Use voxels above mean
        >>> transform = tio.Standardize(masking_method=lambda x: x > x.mean())
    """

    def __init__(
        self,
        *,
        masking_method: str | Callable[[Tensor], Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.masking_method = masking_method

    @property
    def supports_per_instance_params(self) -> bool:
        return True

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Compute mean and std for each image in the batch.

        When per-instance augmentation is active, statistics are
        computed independently per sample. Otherwise a single
        `(mean, std)` pair is computed from every sample pooled
        together and shared by all of them, reproducing the legacy
        batch-shared behavior promised by `per_instance=False`.

        Stored under one reserved "_stats" key (rather than as
        top-level per-name keys) so an image literally named
        `_batch_size`, `_batched_keys`, or `_keep` can't collide with
        `_tag_batched`'s own bookkeeping.

        Returns:
            Dict with `_stats`, mapping each image name to either one
            `(mean, std)` pair per sample, or a single shared pair.
        """
        n = self._resolve_n(batch)
        images = self._get_images(batch)
        stats: dict[str, Any] = {}
        for name, img_batch in images.items():
            if n is not None:
                stats[name] = [
                    _mean_std(self.masking_method, img_batch, batch, name, index)
                    for index in range(len(img_batch.data))
                ]
            else:
                # Shared: pool every sample's (masked) voxels together so
                # the whole batch is standardized with one consistent
                # mean and std.
                stats[name] = _mean_std(
                    self.masking_method, img_batch, batch, name, None
                )
        params: dict[str, Any] = {"_stats": stats}
        self._tag_batched(params, batch, n, None, ["_stats"])
        return params

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Subtract mean and divide by std for each selected image."""
        stats = params.get("_stats", {})
        for name, img_batch in self._get_images(batch).items():
            if name not in stats:
                continue
            data = img_batch.data.float()
            value = stats[name]
            per_sample = value if isinstance(value, list) else [value] * len(data)
            for index, (mean, std) in enumerate(per_sample):
                if std == 0:
                    msg = (
                        f"Standard deviation is zero for masked values in"
                        f' "{name}" (sample {index}). Cannot standardize.'
                    )
                    raise RuntimeError(msg)
                data[index] = (data[index] - mean) / std
            img_batch.data = data
        return batch

    @property
    def invertible(self) -> bool:
        """Whether this transform can be inverted."""
        return True

    def inverse(self, params: dict[str, Any]) -> _StandardizeInverse:
        """Build the inverse using the recorded mean and std."""
        return _StandardizeInverse(stats=params.get("_stats", {}), copy=False)


class _StandardizeInverse(IntensityTransform):
    """Inverse of Standardize for history replay."""

    def __init__(
        self,
        *,
        stats: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._stats = stats

    def make_params(self, batch: SubjectsBatch) -> dict[str, Any]:
        """Return empty params; all state is in instance attributes."""
        return {}

    def apply_transform(
        self,
        batch: SubjectsBatch,
        params: dict[str, Any],
    ) -> SubjectsBatch:
        """Reverse the standardization: `data * std + mean`."""
        for name, img_batch in self._get_images(batch).items():
            if name not in self._stats:
                continue
            data = img_batch.data.float()
            # A list means per-instance stats, one entry per sample (or a
            # single entry once SubjectsBatch.unbatch slices per-instance
            # history down to one subject). A plain tuple means the stats
            # are shared across the whole batch (per_instance=False), so
            # replicate it to match the batch size before restoring.
            value = self._stats[name]
            sample_stats = value if isinstance(value, list) else [value] * len(data)
            for index, (mean, std) in enumerate(sample_stats):
                if std == 0:
                    continue
                data[index] = data[index] * std + mean
            img_batch.data = data
        return batch


def _get_mask(
    masking_method: str | Callable[[Tensor], Tensor] | None,
    img_batch: ImagesBatch,
    batch: SubjectsBatch,
    index: int | None = 0,
) -> Tensor | None:
    """Resolve a masking method to a boolean tensor or `None`.

    Args:
        masking_method: `None`, a string key, or a callable.
        img_batch: The image batch being processed.
        batch: The full subject batch (for string-key lookup).
        index: Index of the sample in the batch to build the mask for,
            or `None` to pool the whole batch into one mask.

    Returns:
        Boolean mask tensor, or `None` for no masking.
    """
    if masking_method is None:
        return None
    sample = img_batch.data if index is None else img_batch.data[index]
    if callable(masking_method) and not isinstance(masking_method, str):
        return masking_method(sample).bool()
    if isinstance(masking_method, str):
        if masking_method not in batch.images:
            msg = (
                f'Masking method "{masking_method}" not found in batch images.'
                f" Available: {list(batch.images.keys())}"
            )
            raise KeyError(msg)
        mask_batch = batch.images[masking_method]
        if not issubclass(mask_batch._image_class, LabelMap):
            msg = f'Masking method "{masking_method}" must refer to a LabelMap.'
            raise TypeError(msg)
        mask_sample = mask_batch.data if index is None else mask_batch.data[index]
        return mask_sample.bool()
    msg = f"masking_method must be None, str, or callable, got {type(masking_method)}"
    raise TypeError(msg)


def _mean_std(
    masking_method: str | Callable[[Tensor], Tensor] | None,
    img_batch: ImagesBatch,
    batch: SubjectsBatch,
    name: str,
    index: int | None,
) -> tuple[float, float]:
    """Compute `(mean, std)` for one sample, or pooled over the whole batch.

    Args:
        masking_method: `None`, a string key, or a callable.
        img_batch: The image batch being processed.
        batch: The full subject batch (for string-key lookup).
        name: Image name, used in the empty-mask warning.
        index: Index of the sample to compute statistics for, or
            `None` to pool every sample in the batch together.

    Returns:
        `(mean, std)` tuple.
    """
    mask = _get_mask(masking_method, img_batch, batch, index)
    tensor = img_batch.data if index is None else img_batch.data[index]
    values = tensor[mask.expand_as(tensor)] if mask is not None else tensor.reshape(-1)
    if values.numel() == 0:
        warnings.warn(
            f'Mask is empty for "{name}". Using all voxels.',
            RuntimeWarning,
            stacklevel=3,
        )
        values = tensor.reshape(-1)
    mean = float(values.float().mean().item())
    std = float(values.float().std().item())
    return mean, std


# Backwards-compatible alias.
ZNormalization = Standardize
