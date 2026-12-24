"""Tests for Standardize (z-score normalization)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import torchio as tio


def _make_subject(with_label: bool = False) -> tio.Subject:
    torch.manual_seed(42)
    data = torch.randn(1, 10, 10, 10) * 50 + 100  # mean ~100, std ~50
    kwargs: dict = {"t1": tio.ScalarImage(data)}
    if with_label:
        mask = torch.zeros(1, 10, 10, 10)
        mask[0, 2:8, 2:8, 2:8] = 1
        kwargs["brain"] = tio.LabelMap(mask)
    return tio.Subject(**kwargs)


class TestBasic:
    def test_output_has_zero_mean_unit_std(self) -> None:
        subject = _make_subject()
        result = tio.Standardize()(subject)
        data = result.t1.data
        assert abs(data.mean().item()) < 0.01
        assert abs(data.std().item() - 1.0) < 0.01

    def test_leaves_label_maps_unchanged(self) -> None:
        subject = _make_subject(with_label=True)
        original = subject.brain.data.clone()
        result = tio.Standardize()(subject)
        torch.testing.assert_close(result.brain.data, original)


class TestMasking:
    def test_masking_with_label_key(self) -> None:
        subject = _make_subject(with_label=True)
        result = tio.Standardize(masking_method="brain")(subject)
        assert result.t1.data.shape == subject.t1.data.shape

    def test_masking_with_callable(self) -> None:
        subject = _make_subject()
        result = tio.Standardize(masking_method=lambda x: x > 100)(subject)
        assert result.t1.data.shape == subject.t1.data.shape

    def test_masking_key_not_found(self) -> None:
        subject = _make_subject()
        with pytest.raises(KeyError, match="nonexistent"):
            tio.Standardize(masking_method="nonexistent")(subject)

    def test_masking_not_labelmap(self) -> None:
        subject = tio.Subject(
            t1=tio.ScalarImage(torch.rand(1, 4, 4, 4)),
            t2=tio.ScalarImage(torch.rand(1, 4, 4, 4)),
        )
        with pytest.raises(TypeError, match="LabelMap"):
            tio.Standardize(masking_method="t2")(subject)


class TestEdgeCases:
    def test_zero_std_raises(self) -> None:
        data = torch.ones(1, 4, 4, 4) * 42.0
        subject = tio.Subject(t1=tio.ScalarImage(data))
        with pytest.raises(RuntimeError, match="zero"):
            tio.Standardize()(subject)

    def test_empty_mask_warns(self) -> None:
        subject = _make_subject()
        with pytest.warns(RuntimeWarning, match="empty"):
            tio.Standardize(
                masking_method=lambda x: torch.zeros_like(x, dtype=torch.bool),
            )(subject)


class TestInverse:
    def test_inverse_restores_values(self) -> None:
        subject = _make_subject()
        original = subject.t1.data.clone()
        transformed = tio.Standardize()(subject)
        restored = transformed.apply_inverse_transform()
        np.testing.assert_allclose(
            restored.t1.data.numpy(),
            original.numpy(),
            atol=1e-4,
        )


class TestExports:
    def test_available_at_top_level(self) -> None:
        assert hasattr(tio, "Standardize")

    def test_znormalization_alias(self) -> None:
        assert tio.ZNormalization is tio.Standardize


class TestBatch:
    def test_stats_are_computed_per_sample(self) -> None:
        torch.manual_seed(0)
        quiet = tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) + 10))
        loud = tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) * 50 + 1000))
        batch = tio.SubjectsBatch.from_subjects([quiet, loud])

        data = tio.Standardize()(batch).images["t1"].data

        # Every sample must be standardized with its own mean and std, not
        # with the statistics of the first sample in the batch.
        for index in range(len(data)):
            assert abs(data[index].mean().item()) < 0.01
            assert abs(data[index].std().item() - 1.0) < 0.01

    def test_batch_matches_subject_by_subject(self) -> None:
        torch.manual_seed(0)
        subjects = [
            tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) * scale + shift))
            for scale, shift in ((1.0, 10.0), (50.0, 1000.0), (0.5, -5.0))
        ]
        batched = tio.Standardize()(tio.SubjectsBatch.from_subjects(subjects))

        for index, subject in enumerate(subjects):
            alone = tio.Standardize()(subject)
            torch.testing.assert_close(
                batched.images["t1"].data[index],
                alone.t1.data,
                atol=1e-5,
                rtol=0,
            )

    def test_unbatch_then_invert_restores_each_subject(self) -> None:
        torch.manual_seed(0)
        subjects = [
            tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) * scale + shift))
            for scale, shift in ((1.0, 10.0), (50.0, 1000.0), (0.5, -5.0))
        ]
        originals = [subject.t1.data.clone() for subject in subjects]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        transformed = tio.Standardize()(batch)

        for index, original in enumerate(originals):
            restored = transformed.unbatch()[index].apply_inverse_transform()
            torch.testing.assert_close(
                restored.t1.data,
                original,
                atol=1e-4,
                rtol=0,
            )

    def test_image_named_like_reserved_key_does_not_collide(self) -> None:
        # An image literally named "_batch_size" must not overwrite
        # _tag_batched's own bookkeeping: per-image stats are kept under
        # a reserved "_stats" key, not as top-level dict keys.
        torch.manual_seed(0)
        subjects = [
            tio.Subject(_batch_size=tio.ScalarImage(torch.randn(1, 4, 4, 4) + 10))
            for _ in range(2)
        ]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        result = tio.Standardize()(batch)
        params = result.applied_transforms[-1].params
        assert params["_batch_size"] == 2
        data = result.images["_batch_size"].data
        for index in range(len(data)):
            assert abs(data[index].mean().item()) < 0.01
            assert abs(data[index].std().item() - 1.0) < 0.01

    def test_per_instance_false_gives_shared_statistics(self) -> None:
        torch.manual_seed(0)
        quiet = tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) + 10))
        loud = tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) * 50 + 1000))
        batch = tio.SubjectsBatch.from_subjects([quiet, loud])

        transform = tio.Standardize(per_instance=False)
        result = transform(batch)
        params = result.applied_transforms[-1].params

        # Shared, not per-sample: a single (mean, std) pair for the image,
        # and no per-instance bookkeeping to slice on unbatch.
        assert "_batched_keys" not in params
        assert isinstance(params["_stats"]["t1"], tuple)

        # The pooled statistics come from both samples, not just one, so
        # "quiet" (mean ~10) is standardized with a much larger std than
        # its own, landing it far from zero mean / unit std.
        data = result.images["t1"].data
        assert abs(data[0].mean().item() - 0.0) > 0.5
        assert abs(data[0].std().item() - 1.0) > 0.5

    def test_per_instance_false_inverse_restores_every_sample(self) -> None:
        # The shared (mean, std) pair must be replicated across the whole
        # batch on the inverse path too, not just applied to sample 0.
        torch.manual_seed(0)
        subjects = [
            tio.Subject(t1=tio.ScalarImage(torch.randn(1, 4, 4, 4) * scale + shift))
            for scale, shift in ((1.0, 10.0), (50.0, 1000.0), (0.5, -5.0), (2.0, 20.0))
        ]
        originals = [subject.t1.data.clone() for subject in subjects]
        batch = tio.SubjectsBatch.from_subjects(subjects)
        transform = tio.Standardize(per_instance=False)
        transformed = transform(batch)

        restored = transformed.apply_inverse_transform()
        for index, original in enumerate(originals):
            torch.testing.assert_close(
                restored.images["t1"].data[index],
                original,
                atol=1e-4,
                rtol=0,
            )

    def test_inverse_with_history_from_json(self) -> None:
        # JSON has no tuples, so one shared pair comes back as a list. It must
        # not be taken for a list with one pair per sample.
        subject = _make_subject()
        original = subject.t1.data.clone()
        result = tio.Standardize()(subject)
        step = result.applied_transforms[-1]
        step.params = json.loads(json.dumps(step.params))
        restored = result.apply_inverse_transform()
        torch.testing.assert_close(restored.t1.data, original, atol=1e-3, rtol=0)

    def test_masking_function_always_gets_one_image(self) -> None:
        # The shape must be (C, I, J, K) for a subject and for a batch.
        shapes = []

        def above_mean(tensor: torch.Tensor) -> torch.Tensor:
            shapes.append(tuple(tensor.shape))
            return tensor > tensor.mean()

        subject = _make_subject()
        batch = tio.SubjectsBatch.from_subjects([subject, subject])
        tio.Standardize(masking_method=above_mean)(subject)
        tio.Standardize(masking_method=above_mean)(batch)
        tio.Standardize(masking_method=above_mean, per_instance=False)(batch)
        assert set(shapes) == {(1, 10, 10, 10)}


class TestDocstring:
    def test_make_params_docstring_matches_behavior(self) -> None:
        doc = tio.Standardize.make_params.__doc__
        assert doc is not None
        assert "_stats" in doc
        assert "per sample" in doc
