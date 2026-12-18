import numpy as np
import torch
import torchvision
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType, CalibrationMethod

from common import load_teacher, load_student, get_split, normalize_images, count_params, save_params
from common import get_predictions, get_loaders


def export_onnx(model, path):
    model = model.cpu()
    model.eval()
    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        model, dummy, path,
        opset_version=17,
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def save_data():
    test = torchvision.datasets.CIFAR10("data", train=False, download=True)
    np.save("models/data/test_x.npy", test.data)
    np.save("models/data/test_y.npy", np.array(test.targets, dtype=np.int64))

    train = torchvision.datasets.CIFAR10("data", train=True, download=True)
    train_idx, val_idx = get_split()
    calib_idx = val_idx[:512]
    np.save("models/data/calib_x.npy", train.data[calib_idx])


class CalibReader(CalibrationDataReader):
    def __init__(self, images):
        self.images = images
        self.i = 0

    def get_next(self):
        if self.i >= len(self.images):
            return None
        x = self.images[self.i:self.i + 1]
        self.i += 1
        return {"input": x}


def make_v1():
    calib = normalize_images(np.load("models/data/calib_x.npy"))
    quantize_static(
        "models/V0.onnx", "models/V1.onnx", CalibReader(calib),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )


def main():
    save_data()

    teacher = load_teacher()
    train_loader, val_loader, test_loader = get_loaders()
    teacher_preds, labels = get_predictions(teacher, test_loader)
    np.save("models/data/teacher_test_pred.npy", teacher_preds)

    export_onnx(teacher, "models/V0.onnx")
    save_params("V0", count_params(teacher))
    print("V0 done")

    make_v1()
    save_params("V1", count_params(teacher))
    print("V1 done")

    for name in ["V2", "V3", "V4"]:
        model = load_student(name)
        export_onnx(model, "models/" + name + ".onnx")
        save_params(name, count_params(model))
        print(name, "done")


if __name__ == "__main__":
    main()
