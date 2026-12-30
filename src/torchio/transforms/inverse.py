"""Inverse transform utilities."""

from __future__ import annotations

import warnings
from typing import Any

from .compose import Compose
from .transform import _TRANSFORM_REGISTRY
from .transform import AppliedTransform
from .transform import IntensityTransform
from .transform import Transform


def get_inverse_transform(
    history: list[AppliedTransform],
    *,
    warn: bool = True,
    ignore_intensity: bool = False,
) -> Compose:
    """Build a Compose that inverts a list of applied transforms.

    Walks the history in reverse order. For each invertible transform,
    calls `transform.inverse(params)` to get the inverse transform
    instance. Non-invertible transforms are skipped.

    Args:
        history: List of `AppliedTransform` records.
        warn: Issue a warning for non-invertible transforms.
        ignore_intensity: Skip all intensity transforms.

    Returns:
        A `Compose` of inverse transforms.
    """
    steps: list[Transform] = []
    for trace in reversed(history):
        cls = _TRANSFORM_REGISTRY.get(trace.name)
        if cls is None:
            if warn:
                warnings.warn(
                    f"Unknown transform {trace.name!r} in history, skipping",
                    stacklevel=2,
                )
            continue
        if ignore_intensity and issubclass(cls, IntensityTransform):
            continue
        instance = object.__new__(cls)
        if not instance.invertible:
            if warn:
                warnings.warn(
                    f"{trace.name} is not invertible, skipping",
                    stacklevel=2,
                )
            continue
        try:
            inverse = instance.inverse(trace.params)
        except ValueError as error:
            # invertible=True only means this class CAN be inverted in general;
            # the recorded params for this particular call can still make it
            # impossible (e.g. RemapLabels merging two labels into one). Skip
            # just this step so earlier/later steps still get undone, instead
            # of letting the whole Compose fail to build.
            if warn:
                warnings.warn(
                    f"Could not invert {trace.name}, skipping: {error}",
                    stacklevel=2,
                )
            continue
        inverse.include = trace.include
        inverse.exclude = trace.exclude
        steps.append(inverse)
    # copy=True (the default) so applying the inverse does not mutate the
    # caller's data in place, matching every other transform.
    return Compose(steps)


def apply_inverse_transform(
    data: Any,
    *,
    warn: bool = True,
    ignore_intensity: bool = False,
) -> Any:
    """Apply the inverse of all recorded transforms on the data.

    Works on any type that has `applied_transforms` (Subject,
    SubjectsBatch, Image, etc.). Non-invertible transforms are skipped.

    Args:
        data: Transformed data with an `applied_transforms` attribute.
        warn: Issue a warning for non-invertible transforms.
        ignore_intensity: Skip all intensity transforms.

    Returns:
        Data with transforms undone, same type as input.
    """
    if not hasattr(data, "applied_transforms"):
        return data
    # Batches with per-element histories (from per-instance OneOf/SomeOf)
    # know how to invert each element; delegate to their own method.
    if getattr(data, "_per_element_history", None) is not None:
        return data.apply_inverse_transform(
            warn=warn,
            ignore_intensity=ignore_intensity,
        )
    inverse = get_inverse_transform(
        data.applied_transforms,
        warn=warn,
        ignore_intensity=ignore_intensity,
    )
    result = inverse(data)
    if hasattr(result, "applied_transforms"):
        result.applied_transforms = []
    return result
