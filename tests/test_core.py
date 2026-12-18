import os
import sys

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import Student, make_teacher, count_params
from optim import compare_with_torch
from prune import prune_student
from quantize import quantize_act, dequantize_act, get_act_params, quantize_weight, dequantize_weight
from tree_mimic import fidelity
from export import export_onnx


def test_v0_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(42)
    model = make_teacher()
    if os.path.exists("checkpoints/teacher.pt"):
        model.load_state_dict(torch.load("checkpoints/teacher.pt", map_location="cpu"))
    model.eval()
    path = str(tmp_path / "v0.onnx")
    export_onnx(model, path)

    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        expected = model(x).numpy()
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": x.numpy()})[0]
    assert np.abs(got - expected).max() < 1e-4


def test_activation_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(10000) * 3
    scale, zp = get_act_params(x.min().item(), x.max().item())
    x2 = dequantize_act(quantize_act(x, scale, zp), scale, zp)
    assert (x2 - x).abs().max().item() <= scale / 2 + 1e-6


def test_weight_roundtrip():
    torch.manual_seed(0)
    w = torch.randn(16, 8, 3, 3)
    q, scale = quantize_weight(w)
    assert q.dtype == torch.int8
    assert q.min() >= -127 and q.max() <= 127
    error = (dequantize_weight(q, scale) - w).abs()
    assert (error <= scale.view(-1, 1, 1, 1) / 2 + 1e-6).all()


def test_pruned_is_smaller():
    big = Student()
    small = prune_student(big, 0.5)
    assert count_params(small) < count_params(big)
    assert small.widths == (16, 32, 64)
    out = small(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)


def test_fidelity_uses_teacher():
    labels = np.array([0, 1, 2, 3])
    teacher = np.array([1, 1, 2, 0])
    tree = np.array([1, 1, 2, 0])
    assert fidelity(tree, teacher) == 1.0
    assert (tree == labels).mean() == 0.5


def test_sgd_matches_torch():
    assert compare_with_torch("sgd") < 1e-6


def test_adam_matches_torch():
    assert compare_with_torch("adam") < 1e-6


def test_nadam_matches_torch():
    assert compare_with_torch("nadam") < 1e-6
