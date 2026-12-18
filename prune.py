import torch

from common import set_seed, Student, load_student, load_teacher, save_student, count_params
from common import get_loaders, evaluate, device, save_json, get_convs_and_bns
from train_student import train


def get_keep_index(conv, n_keep):
    l1 = conv.weight.detach().abs().sum(dim=(1, 2, 3))
    order = torch.argsort(l1, descending=True)
    keep = order[:n_keep]
    keep, _ = torch.sort(keep)
    return keep


def prune_student(model, ratio=0.5):
    model = model.cpu()
    new_widths = []
    for w in model.widths:
        new_widths.append(int(w * ratio))
    small = Student(new_widths)

    old_convs, old_bns = get_convs_and_bns(model)
    new_convs, new_bns = get_convs_and_bns(small)

    with torch.no_grad():
        prev_keep = torch.arange(3)
        for i in range(len(old_convs)):
            keep = get_keep_index(old_convs[i], new_convs[i].out_channels)
            new_convs[i].weight.copy_(old_convs[i].weight[keep][:, prev_keep])
            new_bns[i].weight.copy_(old_bns[i].weight[keep])
            new_bns[i].bias.copy_(old_bns[i].bias[keep])
            new_bns[i].running_mean.copy_(old_bns[i].running_mean[keep])
            new_bns[i].running_var.copy_(old_bns[i].running_var[keep])
            prev_keep = keep

        small.fc.weight.copy_(model.fc.weight[:, prev_keep])
        small.fc.bias.copy_(model.fc.bias)
    return small


def main():
    set_seed()
    v3 = load_student("V3")
    small = prune_student(v3, 0.5)
    print("params before:", count_params(v3), "after:", count_params(small))

    train_loader, val_loader, test_loader = get_loaders()
    small = small.to(device)
    acc_before = evaluate(small, test_loader)
    print("acc after pruning, before fine-tune:", round(acc_before * 100, 2))

    teacher = load_teacher()
    for p in teacher.parameters():
        p.requires_grad = False

    small, log = train(small, 15, 0.01, "sgd", "kd", teacher, "V4")
    log["acc_before_finetune"] = acc_before
    save_json(log, "logs/V4.json")
    save_student(small, "V4")


if __name__ == "__main__":
    main()
