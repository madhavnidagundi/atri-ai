import os
import json
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

SEED = 42
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

device = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("models/data", exist_ok=True)
os.makedirs("logs", exist_ok=True)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def get_lr(base_lr, step, total_steps):
    return 0.5 * base_lr * (1 + math.cos(math.pi * step / total_steps))


def get_split():
    dataset = torchvision.datasets.CIFAR10("data", train=True, download=True)
    labels = np.array(dataset.targets)
    rng = np.random.RandomState(SEED)
    val_idx = []
    for c in range(10):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        for i in idx[:500]:
            val_idx.append(i)
    val_idx = np.sort(np.array(val_idx))
    train_idx = np.setdiff1d(np.arange(len(labels)), val_idx)
    return train_idx, val_idx


train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_loaders(batch_size=128):
    train_idx, val_idx = get_split()
    train_data = torchvision.datasets.CIFAR10("data", train=True, transform=train_transform)
    val_data = torchvision.datasets.CIFAR10("data", train=True, transform=test_transform)
    test_data = torchvision.datasets.CIFAR10("data", train=False, download=True, transform=test_transform)

    train_data = Subset(train_data, train_idx)
    val_data = Subset(val_data, val_idx)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=2, generator=g)
    val_loader = DataLoader(val_data, batch_size=512, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_data, batch_size=512, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader


def normalize_images(images):
    x = images.astype(np.float32) / 255.0
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    x = x.transpose(0, 3, 1, 2)
    return np.ascontiguousarray(x)


def make_teacher():
    model = torchvision.models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


class Student(nn.Module):
    def __init__(self, widths=(32, 64, 128)):
        super().__init__()
        self.widths = tuple(widths)
        layers = []
        in_ch = 3
        for w in widths:
            layers.append(nn.Conv2d(in_ch, w, 3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(w))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(w, w, 3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(w))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(2))
            in_ch = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[-1], 10)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


def get_convs_and_bns(model):
    convs = []
    bns = []
    for layer in model.features:
        if isinstance(layer, nn.Conv2d):
            convs.append(layer)
        if isinstance(layer, nn.BatchNorm2d):
            bns.append(layer)
    return convs, bns


def count_params(model):
    total = 0
    for p in model.parameters():
        total += p.numel()
    return total


def load_teacher():
    model = make_teacher()
    model.load_state_dict(torch.load("checkpoints/teacher.pt", map_location="cpu"))
    model = model.to(device)
    model.eval()
    return model


def save_student(model, name):
    torch.save({"widths": model.widths, "state_dict": model.state_dict()}, "checkpoints/" + name + ".pt")


def load_student(name):
    ckpt = torch.load("checkpoints/" + name + ".pt", map_location="cpu")
    model = Student(ckpt["widths"])
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    return model


def get_predictions(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            all_preds.append(out.argmax(1).cpu())
            all_labels.append(y)
    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    return preds, labels


def evaluate(model, loader):
    preds, labels = get_predictions(model, loader)
    return float((preds == labels).mean())


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def save_params(name, n):
    path = "models/params.json"
    if os.path.exists(path):
        with open(path) as f:
            info = json.load(f)
    else:
        info = {}
    info[name] = int(n)
    save_json(info, path)
