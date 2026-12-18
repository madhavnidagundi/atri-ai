import os
import json
import torch


class SGD:
    def __init__(self, params, lr=0.05, momentum=0.9, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.buffers = [None for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        with torch.no_grad():
            for i in range(len(self.params)):
                p = self.params[i]
                if p.grad is None:
                    continue
                grad = p.grad + self.weight_decay * p
                if self.buffers[i] is None:
                    self.buffers[i] = grad.clone()
                else:
                    self.buffers[i] = self.momentum * self.buffers[i] + grad
                p -= self.lr * self.buffers[i]


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        with torch.no_grad():
            for i in range(len(self.params)):
                p = self.params[i]
                if p.grad is None:
                    continue
                grad = p.grad + self.weight_decay * p
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad * grad
                m_hat = self.m[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)
                p -= self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)


class NAdam:
    def __init__(self, params, lr=2e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, momentum_decay=4e-3):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.momentum_decay = momentum_decay
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0
        self.mu_product = 1.0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        mu = self.beta1 * (1 - 0.5 * 0.96 ** (self.t * self.momentum_decay))
        mu_next = self.beta1 * (1 - 0.5 * 0.96 ** ((self.t + 1) * self.momentum_decay))
        self.mu_product = self.mu_product * mu
        with torch.no_grad():
            for i in range(len(self.params)):
                p = self.params[i]
                if p.grad is None:
                    continue
                grad = p.grad + self.weight_decay * p
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad * grad
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)
                denom = torch.sqrt(v_hat) + self.eps
                p -= self.lr * (1 - mu) / (1 - self.mu_product) * grad / denom
                p -= self.lr * mu_next / (1 - self.mu_product * mu_next) * self.m[i] / denom


def make_optimizer(name, params, lr, weight_decay=5e-4):
    if name == "sgd":
        return SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "nadam":
        return NAdam(params, lr=lr, weight_decay=weight_decay)
    else:
        print("unknown optimizer", name)
        return None


def small_model():
    torch.manual_seed(42)
    return torch.nn.Sequential(torch.nn.Linear(20, 32), torch.nn.ReLU(), torch.nn.Linear(32, 5))


def compare_with_torch(name, steps=10):
    torch.manual_seed(0)
    x = torch.randn(64, 20)
    y = torch.randint(0, 5, (64,))

    model1 = small_model()
    model2 = small_model()

    if name == "sgd":
        opt1 = SGD(model1.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
        opt2 = torch.optim.SGD(model2.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    elif name == "adam":
        opt1 = Adam(model1.parameters(), lr=1e-3, weight_decay=5e-4)
        opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=5e-4)
    else:
        opt1 = NAdam(model1.parameters(), lr=2e-3, weight_decay=5e-4)
        opt2 = torch.optim.NAdam(model2.parameters(), lr=2e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=5e-4)

    loss_fn = torch.nn.CrossEntropyLoss()
    for i in range(steps):
        opt1.zero_grad()
        loss1 = loss_fn(model1(x), y)
        loss1.backward()
        opt1.step()

        opt2.zero_grad()
        loss2 = loss_fn(model2(x), y)
        loss2.backward()
        opt2.step()

    max_diff = 0
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        diff = (p1 - p2).abs().max().item()
        if diff > max_diff:
            max_diff = diff
    return max_diff


if __name__ == "__main__":
    results = {}
    for name in ["sgd", "adam", "nadam"]:
        diff = compare_with_torch(name)
        results[name] = diff
        if diff < 1e-6:
            print(name, "max diff:", diff, "OK")
        else:
            print(name, "max diff:", diff, "FAIL")
    os.makedirs("logs", exist_ok=True)
    with open("logs/optim_check.json", "w") as f:
        json.dump(results, f, indent=2)
