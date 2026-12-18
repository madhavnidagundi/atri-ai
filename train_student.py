import sys
import time

import torch
import torch.nn.functional as F

from common import set_seed, get_loaders, Student, get_lr, evaluate, load_teacher, save_student, device, save_json
from optim import make_optimizer


def kd_loss(student_out, teacher_out, labels, T=4.0, alpha=0.9):
    log_p_student = F.log_softmax(student_out / T, dim=1)
    p_teacher = F.softmax(teacher_out / T, dim=1)
    kl = (p_teacher * (torch.log(p_teacher + 1e-12) - log_p_student)).sum(dim=1).mean()
    ce = F.cross_entropy(student_out, labels)
    return alpha * T * T * kl + (1 - alpha) * ce


def train(model, epochs, lr, optim_name, mode, teacher, name):
    train_loader, val_loader, test_loader = get_loaders(128)
    model = model.to(device)
    optimizer = make_optimizer(optim_name, model.parameters(), lr)

    total_steps = epochs * len(train_loader)
    step = 0
    train_losses = []
    val_accs = []
    best_val = 0
    best_epoch = 0
    start = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        count = 0
        for x, y in train_loader:
            optimizer.lr = get_lr(lr, step, total_steps)
            step += 1

            x = x.to(device)
            y = y.to(device)
            out = model(x)
            if mode == "kd":
                with torch.no_grad():
                    teacher_out = teacher(x)
                loss = kd_loss(out, teacher_out, y)
            else:
                loss = F.cross_entropy(out, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            count += x.size(0)

        val_acc = evaluate(model, val_loader)
        train_losses.append(total_loss / count)
        val_accs.append(val_acc)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch + 1
        print(name, "epoch", epoch + 1, "loss", round(total_loss / count, 4), "val acc", round(val_acc * 100, 2))

    train_time = time.time() - start
    test_acc = evaluate(model, test_loader)
    print(name, "test acc", round(test_acc * 100, 2), "best val", round(best_val * 100, 2), "at epoch", best_epoch)

    log = {
        "train_loss": train_losses,
        "val_acc": val_accs,
        "test_acc": test_acc,
        "best_val_acc": best_val,
        "best_epoch": best_epoch,
        "train_time_s": train_time,
        "optimizer": optim_name,
        "mode": mode,
        "lr": lr,
        "epochs": epochs,
    }
    save_json(log, "logs/" + name + ".json")
    return model, log


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--run":
        print("usage: python train_student.py --run V2|O2|O3|V3")
        return
    run = sys.argv[2]

    if run == "V2":
        mode, optim_name, lr = "ce", "sgd", 0.05
    elif run == "O2":
        mode, optim_name, lr = "ce", "adam", 1e-3
    elif run == "O3":
        mode, optim_name, lr = "ce", "nadam", 2e-3
    elif run == "V3":
        mode, optim_name, lr = "kd", "sgd", 0.05
    else:
        print("unknown run", run)
        return

    set_seed()
    teacher = None
    if mode == "kd":
        teacher = load_teacher()
        for p in teacher.parameters():
            p.requires_grad = False

    model = Student()
    model, log = train(model, 30, lr, optim_name, mode, teacher, run)
    save_student(model, run)
    if run == "V2":
        save_json(log, "logs/O1.json")


if __name__ == "__main__":
    main()
