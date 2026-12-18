import time
import torch
import torch.nn.functional as F

from common import set_seed, get_loaders, make_teacher, get_lr, evaluate, device, save_json

EPOCHS = 30
LR = 0.1


def main():
    set_seed()
    train_loader, val_loader, test_loader = get_loaders(128)
    model = make_teacher().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)

    total_steps = EPOCHS * len(train_loader)
    step = 0
    train_losses = []
    val_accs = []
    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        count = 0
        for x, y in train_loader:
            lr = get_lr(LR, step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            step += 1

            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = F.cross_entropy(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            count += x.size(0)

        val_acc = evaluate(model, val_loader)
        train_losses.append(total_loss / count)
        val_accs.append(val_acc)
        print("epoch", epoch + 1, "loss", round(total_loss / count, 4), "val acc", round(val_acc * 100, 2))

    test_acc = evaluate(model, test_loader)
    print("teacher test acc:", round(test_acc * 100, 2))
    torch.save(model.state_dict(), "checkpoints/teacher.pt")

    log = {
        "train_loss": train_losses,
        "val_acc": val_accs,
        "test_acc": test_acc,
        "train_time_s": time.time() - start,
    }
    save_json(log, "logs/teacher.json")


if __name__ == "__main__":
    main()
