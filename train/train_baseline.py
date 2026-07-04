"""
Baseline CNN 训练 — 无注意力
"""
import torch, json
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from src.model import BaseCNN
from src.loss import LabelSmoothingCE
from src.utils import set_seed, train_one_epoch, evaluate


def main():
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

    trainset = ImageFolder("./data/split/Train", transform=train_transform)
    valset   = ImageFolder("./data/split/Valid", transform=eval_transform)
    testset  = ImageFolder("./data/split/Test",  transform=eval_transform)
    num_classes = len(trainset.classes)
    print(f"Classes: {trainset.classes}  |  Train: {len(trainset)}  Val: {len(valset)}  Test: {len(testset)}")

    trainloader = DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)
    valloader   = DataLoader(valset,   batch_size=64, shuffle=False, num_workers=2)
    testloader  = DataLoader(testset,  batch_size=64, shuffle=False, num_workers=2)

    model = BaseCNN(num_classes=num_classes).to(device)
    criterion = LabelSmoothingCE(smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    EPOCHS, warmup = 60, 3
    best_val_acc, patience, patience_counter = 0.0, 12, 0
    history = []  # 记录每轮指标

    for epoch in range(1, EPOCHS + 1):
        mixup_alpha = 0.0 if epoch <= warmup else 0.2
        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device, mixup_alpha)
        val_loss, val_acc, _, _ = evaluate(model, valloader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        print(f"Epoch {epoch:2d} | TrainLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | ValAcc {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc, patience_counter = val_acc, 0
            torch.save(model.state_dict(), "weights/baseline_cnn_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load("weights/baseline_cnn_best.pth"))
    _, test_acc, _, _ = evaluate(model, testloader, criterion, device)
    print(f"\nBaseline CNN Final — Val: {best_val_acc:.2f}%  Test: {test_acc:.2f}%")

    with open("results/history/history_baseline.json", "w") as f:
        json.dump({"history": history, "test_acc": test_acc, "val_acc": best_val_acc}, f)


if __name__ == "__main__":
    main()
