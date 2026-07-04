"""
EMA-ResNet 训练 — 情绪注意力 + GoalGapLoss 惩罚机制 + 温度正则化
"""
import torch, json
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from src.model import EMResNet
from src.loss import GoalGapLoss
from src.utils import set_seed, mixup_data, mixup_criterion, evaluate


def main(data_root="./data/split", save_prefix="best_model", lambda_T=0.01):
    """lambda_T: 温度惩罚系数，0=无惩罚，0.01=温和惩罚"""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    trainset = ImageFolder(f"{data_root}/Train", transform=train_transform)
    valset   = ImageFolder(f"{data_root}/Valid", transform=eval_transform)
    testset  = ImageFolder(f"{data_root}/Test",  transform=eval_transform)
    num_classes = len(trainset.classes)
    print(f"Classes: {trainset.classes}  |  Train: {len(trainset)}  Val: {len(valset)}  Test: {len(testset)}")

    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)
    valloader   = DataLoader(valset,   batch_size=64, shuffle=False, num_workers=2)
    testloader  = DataLoader(testset,  batch_size=64, shuffle=False, num_workers=2)

    model = EMResNet(num_classes=num_classes, pretrained=True).to(device)
    model.freeze_backbone(freeze_layer1=True, freeze_layer2=True)

    criterion = GoalGapLoss(gamma=2.0, alpha=1.0)

    log_T_params, other_params = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if 'log_T' in name:
                log_T_params.append(p)
            else:
                other_params.append(p)
    lr_T = 5e-2  # 温度参数单独高学习率，补偿梯度消失
    optimizer = torch.optim.AdamW([
        {'params': other_params, 'lr': 1e-3, 'weight_decay': 1e-4},
        {'params': log_T_params, 'lr': lr_T, 'weight_decay': 0.0},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    EPOCHS, warmup = 80, 5
    best_val_acc, patience, patience_counter, best_epoch = 0.0, 15, 0, 0
    history = []

    print(f"lambda_T = {lambda_T}  (T penalty: {lambda_T} * ((T3-1)^2 + (T4-1)^2))")

    for epoch in range(1, EPOCHS + 1):
        mixup_alpha = 0.0 if epoch <= warmup else 0.2

        if epoch == warmup + 1:
            for name, p in model.named_parameters():
                if 'layer1' in name:
                    p.requires_grad = True
                    optimizer.param_groups[0]['params'].append(p)
            print("  -> Unfroze layer1")
        if epoch == 10:
            for name, p in model.named_parameters():
                if 'layer2' in name:
                    p.requires_grad = True
                    optimizer.param_groups[0]['params'].append(p)
            print("  -> Unfroze layer2")

        # ---- 内联训练循环（方便加入温度惩罚） ----
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for imgs, labels in trainloader:
            imgs, labels = imgs.to(device), labels.to(device)

            if mixup_alpha > 0:
                imgs, labels_a, labels_b, lam = mixup_data(imgs, labels, mixup_alpha, device)
                outputs = model(imgs)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            if lambda_T > 0:
                T3 = model.att3.log_T.exp()
                T4 = model.att4.log_T.exp()
                loss = loss + lambda_T * ((T3 - 1)**2 + (T4 - 1)**2)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            if mixup_alpha <= 0:
                _, pred = outputs.max(1)
                total += labels.size(0)
                correct += pred.eq(labels).sum().item()

        train_loss = total_loss / len(trainloader)
        train_acc = 100.0 * correct / total if total > 0 else 0.0
        # ---- 训练循环结束 ----

        val_loss, val_acc, _, _ = evaluate(model, valloader, criterion, device)
        scheduler.step()
        T3 = model.att3.log_T.exp().item()
        T4 = model.att4.log_T.exp().item()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "T3": T3, "T4": T4})
        print(f"Epoch {epoch:2d} | TrainLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | "
              f"ValAcc {val_acc:.2f}% | T3={T3:.3f} T4={T4:.3f}")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, patience_counter = val_acc, epoch, 0
            torch.save(model.state_dict(), f"weights/{save_prefix}_final.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (best: {best_val_acc:.2f}% @ epoch {best_epoch})")
                break

    model.load_state_dict(torch.load(f"weights/{save_prefix}_final.pth"))
    _, test_acc, _, _ = evaluate(model, testloader, criterion, device)
    print(f"\nEMA-ResNet Final — Val: {best_val_acc:.2f}%  Test: {test_acc:.2f}%")

    with open(f"results/history/history_{save_prefix}.json", "w") as f:
        json.dump({"history": history, "test_acc": test_acc, "val_acc": best_val_acc}, f)


if __name__ == "__main__":
    main()
