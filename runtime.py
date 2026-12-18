import os
import json
import numpy as np
import onnxruntime as ort
import joblib

MODEL_DIR = os.environ.get("MODEL_DIR", "/models")
if not os.path.exists(MODEL_DIR):
    MODEL_DIR = "models"
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def preprocess(img):
    x = img.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    x = x.transpose(2, 0, 1)
    x = x[None]
    return np.ascontiguousarray(x)


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def make_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def get_best_depths():
    with open(MODEL_DIR + "/tree_best.json") as f:
        return json.load(f)


class OnnxModel:
    def __init__(self, name):
        path = MODEL_DIR + "/" + name + ".onnx"
        self.sess = make_session(path)
        self.files = [path]

    def proba(self, x):
        out = self.sess.run(None, {"input": x})[0]
        return softmax(out[0])


class TreeModel:
    def __init__(self, kind, depth):
        path = MODEL_DIR + "/" + kind + "_d" + str(depth) + ".joblib"
        self.tree = joblib.load(path)
        self.files = [path]
        self.prefix = None
        if kind == "T2" or kind == "T3":
            prefix_path = MODEL_DIR + "/" + kind + "_prefix.onnx"
            self.prefix = make_session(prefix_path)
            self.files.append(prefix_path)

    def proba(self, x):
        if self.prefix is None:
            features = x.reshape(1, -1)
        else:
            features = self.prefix.run(None, {"input": x})[0]
        p = self.tree.predict_proba(features)[0]
        result = np.zeros(10, dtype=np.float32)
        result[self.tree.classes_] = p
        return result


class Cascade:
    def __init__(self, tau):
        self.tau = tau
        self.tree = TreeModel("T1", get_best_depths()["T1"])
        self.net = OnnxModel("V5")
        self.files = self.tree.files + self.net.files
        self.tree_count = 0
        self.total = 0

    def proba(self, x):
        self.total += 1
        p = self.tree.proba(x)
        if p.max() >= self.tau:
            self.tree_count += 1
            return p
        return self.net.proba(x)


def load_variant(name):
    if name.startswith("V"):
        return OnnxModel(name)
    if name.startswith("C1_"):
        tau = float(name.split("_")[1])
        return Cascade(tau)
    if name in ["T1", "T2", "T3"]:
        return TreeModel(name, get_best_depths()[name])
    if "_d" in name:
        kind, depth = name.split("_d")
        return TreeModel(kind, int(depth))
    print("unknown variant", name)
    return None


def get_param_count(name):
    path = MODEL_DIR + "/params.json"
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        info = json.load(f)
    if name.startswith("C1_"):
        t1 = "T1_d" + str(get_best_depths()["T1"])
        return info.get(t1, 0) + info.get("V5", 0)
    if name in ["T1", "T2", "T3"]:
        name = name + "_d" + str(get_best_depths()[name])
    return info.get(name, 0)
