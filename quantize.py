import os
import numpy as np
import torch
import torch.nn.functional as F
import onnx
import onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper

from common import load_student, normalize_images, set_seed, save_params, save_json, get_convs_and_bns


def quantize_weight(w):
    max_abs = w.abs().reshape(w.shape[0], -1).max(dim=1).values
    max_abs = torch.clamp(max_abs, min=1e-8)
    scale = (max_abs / 127.0).float()
    if w.dim() == 4:
        s = scale.view(-1, 1, 1, 1)
    else:
        s = scale.view(-1, 1)
    q = torch.round(w / s)
    q = torch.clamp(q, -127, 127).to(torch.int8)
    return q, scale


def dequantize_weight(q, scale):
    if q.dim() == 4:
        return q.float() * scale.view(-1, 1, 1, 1)
    return q.float() * scale.view(-1, 1)


def get_act_params(min_val, max_val):
    min_val = min(min_val, 0.0)
    max_val = max(max_val, 0.0)
    scale = (max_val - min_val) / 255.0
    if scale == 0:
        scale = 1e-8
    zero_point = int(round(-min_val / scale))
    zero_point = max(0, min(255, zero_point))
    return np.float32(scale), zero_point


def quantize_act(x, scale, zero_point):
    return torch.clamp(torch.round(x / scale) + zero_point, 0, 255)


def dequantize_act(q, scale, zero_point):
    return (q - zero_point) * scale


def fake_quant(x, scale, zero_point):
    return dequantize_act(quantize_act(x, scale, zero_point), scale, zero_point)


def fold_bn(conv, bn):
    with torch.no_grad():
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = conv.weight * s.view(-1, 1, 1, 1)
        b = bn.bias - bn.running_mean * s
    return w.clone().cpu(), b.clone().cpu()


def build_quant_model(model, calib_x):
    convs, bns = get_convs_and_bns(model)
    weights = []
    biases = []
    for i in range(len(convs)):
        w, b = fold_bn(convs[i], bns[i])
        weights.append(w)
        biases.append(b)
    fc_w = model.fc.weight.detach().cpu().clone()
    fc_b = model.fc.bias.detach().cpu().clone()

    x = torch.from_numpy(calib_x)
    input_range = (x.min().item(), x.max().item())
    relu_ranges = []
    with torch.no_grad():
        for i in range(len(weights)):
            x = F.relu(F.conv2d(x, weights[i], biases[i], padding=1))
            relu_ranges.append((x.min().item(), x.max().item()))
            if i % 2 == 1:
                x = F.max_pool2d(x, 2)
        x = x.mean(dim=(2, 3))
    fc_range = (x.min().item(), x.max().item())

    qmodel = {}
    qmodel["input"] = get_act_params(input_range[0], input_range[1])
    qmodel["convs"] = []
    prev_scale = qmodel["input"][0]
    for i in range(len(weights)):
        wq, ws = quantize_weight(weights[i])
        bias_scale = (prev_scale * ws).float()
        bq = torch.round(biases[i] / bias_scale).to(torch.int32)
        out_params = get_act_params(relu_ranges[i][0], relu_ranges[i][1])
        layer = {"wq": wq, "ws": ws, "bq": bq, "bs": bias_scale, "out": out_params, "pool": i % 2 == 1}
        qmodel["convs"].append(layer)
        prev_scale = out_params[0]

    fc_in = get_act_params(fc_range[0], fc_range[1])
    wq, ws = quantize_weight(fc_w)
    bias_scale = (fc_in[0] * ws).float()
    bq = torch.round(fc_b / bias_scale).to(torch.int32)
    qmodel["fc"] = {"in": fc_in, "wq": wq, "ws": ws, "bq": bq, "bs": bias_scale}
    return qmodel


def fake_quant_forward(qmodel, x):
    with torch.no_grad():
        x = fake_quant(x, qmodel["input"][0], qmodel["input"][1])
        for layer in qmodel["convs"]:
            w = dequantize_weight(layer["wq"], layer["ws"])
            b = layer["bq"].float() * layer["bs"]
            x = F.relu(F.conv2d(x, w, b, padding=1))
            x = fake_quant(x, layer["out"][0], layer["out"][1])
            if layer["pool"]:
                x = F.max_pool2d(x, 2)
        x = x.mean(dim=(2, 3))
        fc = qmodel["fc"]
        x = fake_quant(x, fc["in"][0], fc["in"][1])
        w = dequantize_weight(fc["wq"], fc["ws"])
        b = fc["bq"].float() * fc["bs"]
        x = F.linear(x, w, b)
    return x


nodes = []
initializers = []


def add_const(name, value):
    initializers.append(numpy_helper.from_array(np.asarray(value), name))
    return name


def add_qdq(x, name, scale, zero_point):
    s = add_const(name + "_scale", np.float32(scale))
    z = add_const(name + "_zp", np.uint8(zero_point))
    nodes.append(helper.make_node("QuantizeLinear", [x, s, z], [name + "_q"]))
    nodes.append(helper.make_node("DequantizeLinear", [name + "_q", s, z], [name + "_dq"]))
    return name + "_dq"


def add_dq_weight(name, q, scale, zp_type):
    w = add_const(name + "_int", q.numpy())
    s = add_const(name + "_scale", scale.numpy().astype(np.float32))
    z = add_const(name + "_zp", np.zeros(len(scale), dtype=zp_type))
    nodes.append(helper.make_node("DequantizeLinear", [w, s, z], [name + "_dq"], axis=0))
    return name + "_dq"


def export_qdq_onnx(qmodel, path):
    nodes.clear()
    initializers.clear()

    x = add_qdq("input", "in", qmodel["input"][0], qmodel["input"][1])
    for i in range(len(qmodel["convs"])):
        layer = qmodel["convs"][i]
        w = add_dq_weight("conv" + str(i) + "_w", layer["wq"], layer["ws"], np.int8)
        b = add_dq_weight("conv" + str(i) + "_b", layer["bq"], layer["bs"], np.int32)
        nodes.append(helper.make_node("Conv", [x, w, b], ["conv" + str(i)], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", ["conv" + str(i)], ["relu" + str(i)]))
        x = add_qdq("relu" + str(i), "act" + str(i), layer["out"][0], layer["out"][1])
        if layer["pool"]:
            nodes.append(helper.make_node("MaxPool", [x], ["pool" + str(i)], kernel_shape=[2, 2], strides=[2, 2]))
            x = add_qdq("pool" + str(i), "poolq" + str(i), layer["out"][0], layer["out"][1])

    nodes.append(helper.make_node("GlobalAveragePool", [x], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    fc = qmodel["fc"]
    x = add_qdq("flat", "fc_in", fc["in"][0], fc["in"][1])
    w = add_dq_weight("fc_w", fc["wq"], fc["ws"], np.int8)
    b = add_dq_weight("fc_b", fc["bq"], fc["bs"], np.int32)
    nodes.append(helper.make_node("Gemm", [x, w, b], ["logits"], transB=1))

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 32, 32])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])
    graph = helper.make_graph(nodes, "student_int8", [inp], [out], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def count_quant_params(qmodel):
    n = 0
    for layer in qmodel["convs"]:
        n += layer["wq"].numel() + layer["bq"].numel()
    n += qmodel["fc"]["wq"].numel() + qmodel["fc"]["bq"].numel()
    return n


def onnx_accuracy(path, x, y):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    preds = []
    for i in range(0, len(x), 500):
        out = sess.run(None, {"input": x[i:i + 500]})[0]
        preds.append(out.argmax(1))
    preds = np.concatenate(preds)
    return float((preds == y).mean())


def main():
    set_seed()
    model = load_student("V4").cpu()
    model.eval()
    calib = normalize_images(np.load("models/data/calib_x.npy"))
    test_x = normalize_images(np.load("models/data/test_x.npy"))
    test_y = np.load("models/data/test_y.npy")

    qmodel = build_quant_model(model, calib)

    with torch.no_grad():
        fp32_preds = model(torch.from_numpy(test_x)).argmax(1).numpy()
    fq_preds = fake_quant_forward(qmodel, torch.from_numpy(test_x)).argmax(1).numpy()
    fp32_acc = float((fp32_preds == test_y).mean())
    fq_acc = float((fq_preds == test_y).mean())

    export_qdq_onnx(qmodel, "models/V5.onnx")
    onnx_acc = onnx_accuracy("models/V5.onnx", test_x, test_y)
    save_params("V5", count_quant_params(qmodel))

    gap = abs(fq_acc - onnx_acc) * 100
    print("V4 fp32 acc:", round(fp32_acc * 100, 2))
    print("V5 fake quant acc (pytorch):", round(fq_acc * 100, 2))
    print("V5 onnx acc:", round(onnx_acc * 100, 2))
    print("gap:", round(gap, 2), "pp")
    print("V5 size MB:", os.path.getsize("models/V5.onnx") / 1e6)

    save_json({"v4_fp32_acc": fp32_acc, "v5_fakequant_acc": fq_acc, "v5_onnx_acc": onnx_acc, "gap_pp": gap}, "logs/V5_check.json")


if __name__ == "__main__":
    main()
