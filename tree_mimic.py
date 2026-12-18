import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.tree import DecisionTreeClassifier

from common import device, set_seed, load_teacher, get_split, normalize_images, count_params, save_params, save_json
from export import export_onnx

DEPTHS = [8, 12, 16, 20]


def augment(images):
    rng = np.random.RandomState(42)
    padded = np.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)))
    out = np.zeros_like(images)
    for i in range(len(images)):
        dy = rng.randint(0, 9)
        dx = rng.randint(0, 9)
        img = padded[i, dy:dy + 32, dx:dx + 32]
        if rng.rand() < 0.5:
            img = img[:, ::-1]
        out[i] = img
    return out


class TeacherPrefix(nn.Module):
    def __init__(self, teacher, upto):
        super().__init__()
        layers = [teacher.conv1, teacher.bn1, teacher.relu, teacher.layer1, teacher.layer2]
        if upto == 3:
            layers.append(teacher.layer3)
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        x = self.body(x)
        return x.mean(dim=(2, 3))


def run_teacher(teacher, images):
    prefix2 = TeacherPrefix(teacher, 2)
    prefix3 = TeacherPrefix(teacher, 3)
    preds = []
    feats2 = []
    feats3 = []
    with torch.no_grad():
        for i in range(0, len(images), 500):
            x = torch.from_numpy(normalize_images(images[i:i + 500])).to(device)
            preds.append(teacher(x).argmax(1).cpu().numpy())
            feats2.append(prefix2(x).cpu().numpy())
            feats3.append(prefix3(x).cpu().numpy())
    return np.concatenate(preds), np.concatenate(feats2), np.concatenate(feats3)


def fidelity(tree_preds, teacher_preds):
    tree_preds = np.array(tree_preds)
    teacher_preds = np.array(teacher_preds)
    return float((tree_preds == teacher_preds).mean())


def pixels(images):
    x = normalize_images(images)
    return x.reshape(len(images), -1)


def main():
    set_seed()
    teacher = load_teacher()

    train = torchvision.datasets.CIFAR10("data", train=True, download=True)
    test = torchvision.datasets.CIFAR10("data", train=False, download=True)
    train_idx, val_idx = get_split()

    train_images = train.data[train_idx]
    query_images = np.concatenate([train_images, augment(train_images)])
    print("query set size:", len(query_images))

    query_labels, query_f2, query_f3 = run_teacher(teacher, query_images)

    test_x = test.data
    test_y = np.array(test.targets)
    test_teacher, test_f2, test_f3 = run_teacher(teacher, test_x)

    val_x = train.data[val_idx]
    val_y = np.array(train.targets)[val_idx]
    val_teacher, val_f2, val_f3 = run_teacher(teacher, val_x)

    export_onnx(TeacherPrefix(teacher, 2), "models/T2_prefix.onnx")
    export_onnx(TeacherPrefix(teacher, 3), "models/T3_prefix.onnx")
    teacher = teacher.to(device)
    prefix_params = {"T1": 0, "T2": count_params(TeacherPrefix(teacher, 2)), "T3": count_params(TeacherPrefix(teacher, 3))}

    data = {
        "T1": (pixels(query_images), pixels(test_x), pixels(val_x)),
        "T2": (query_f2, test_f2, val_f2),
        "T3": (query_f3, test_f3, val_f3),
    }

    results = {}
    best_depth = {}
    for name in ["T1", "T2", "T3"]:
        X_query, X_test, X_val = data[name]
        results[name] = {}
        best_val = -1
        for depth in DEPTHS:
            start = time.time()
            tree = DecisionTreeClassifier(criterion="gini", max_depth=depth, min_samples_leaf=5, random_state=42)
            tree.fit(X_query, query_labels)

            test_preds = tree.predict(X_test)
            val_preds = tree.predict(X_val)
            path = "models/" + name + "_d" + str(depth) + ".joblib"
            joblib.dump(tree, path)

            acc = float((test_preds == test_y).mean())
            val_acc = float((val_preds == val_y).mean())
            results[name][str(depth)] = {
                "acc": acc,
                "fidelity": fidelity(test_preds, test_teacher),
                "val_acc": val_acc,
                "val_fidelity": fidelity(val_preds, val_teacher),
                "leaves": int(tree.get_n_leaves()),
                "nodes": int(tree.tree_.node_count),
                "size_mb": os.path.getsize(path) / 1e6,
                "fit_time_s": time.time() - start,
            }
            save_params(name + "_d" + str(depth), tree.tree_.node_count + prefix_params[name])
            print(name, "depth", depth, "acc", round(acc * 100, 2), "fidelity", round(results[name][str(depth)]["fidelity"] * 100, 2), "leaves", tree.get_n_leaves())

            if val_acc > best_val:
                best_val = val_acc
                best_depth[name] = depth

    save_json(results, "logs/trees.json")
    save_json(best_depth, "models/tree_best.json")
    print("best depths:", best_depth)


if __name__ == "__main__":
    main()
