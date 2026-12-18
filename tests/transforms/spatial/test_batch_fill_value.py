import ast
from numbers import Number
from pathlib import Path
from types import SimpleNamespace

import torch


def _load_fill_helpers():
    path = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "torchio"
        / "transforms"
        / "spatial"
        / "spatial.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"_batch_fill_value", "_prepare_fill_value", "_compute_channel_pad_value"}
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(nodes) == 3
    mod = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(mod)

    class _LabelMap:
        pass

    ns = {
        "torch": torch,
        "Tensor": torch.Tensor,
        "Number": Number,
        "LabelMap": _LabelMap,
        "ImagesBatch": object,
        "TypePadValue": str,
        "rearrange": lambda t, pattern: (
            t.view(*t.shape, 1, 1, 1)
            if pattern == "b c -> b c 1 1 1"
            else t.view(1, *t.shape, 1, 1, 1)
        ),
        "_border_mean": lambda t, filter_otsu=False: float(t.mean().item()),
    }
    exec(compile(mod, str(path), "exec"), ns)
    return ns["_batch_fill_value"], ns["_prepare_fill_value"]


def test_batch_fill_value_computes_per_subject_statistics():
    _batch_fill_value, _prepare_fill_value = _load_fill_helpers()

    class _ScalarImage:
        pass

    data = torch.stack(
        [
            torch.full((2, 3, 3, 3), 10.0),
            torch.full((2, 3, 3, 3), 100.0),
        ],
        dim=0,
    )
    img_batch = SimpleNamespace(_image_class=_ScalarImage, data=data)

    for mode in ("minimum", "mean"):
        fill = _batch_fill_value(
            img_batch, default_pad_value=mode, default_pad_label=0.0
        )
        assert fill.shape == (2, 2)
        assert torch.allclose(fill[0], torch.tensor([10.0, 10.0]))
        assert torch.allclose(fill[1], torch.tensor([100.0, 100.0]))

        prepared = _prepare_fill_value(fill, data)
        assert prepared is not None
        assert prepared.shape == (2, 2, 1, 1, 1)
        assert prepared[0, 0].item() == 10.0
        assert prepared[1, 0].item() == 100.0
