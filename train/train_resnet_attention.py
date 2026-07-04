"""
ResNet-18 对照组 — 普通注意力 (无温度)，公平对比 EMA
"""
import torch, json
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from src.model import ResNetSimpleAtt
from src.loss import LabelSmoothingCE
from src.utils import set_seed, train_one_epoch, evaluate


def main(data_root="./data/split", save_prefix="resnet_attention"):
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

    model = ResNetSimpleAtt(num_classes=num_classes, pretrained=True).to(device)
    model.freeze_backbone(freeze_layer1=True, freeze_layer2=True)

    criterion = LabelSmoothingCE(smoothing=0.1)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    EPOCHS, warmup = 80, 5
    best_val_acc, patience, patience_counter, best_epoch = 0.0, 15, 0, 0
    history = []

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

        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device, mixup_alpha)
        val_loss, val_acc, _, _ = evaluate(model, valloader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        print(f"Epoch {epoch:2d} | TrainLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | ValAcc {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, patience_counter = val_acc, epoch, 0
            torch.save(model.state_dict(), f"weights/{save_prefix}_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (best: {best_val_acc:.2f}% @ epoch {best_epoch})")
                break

    model.load_state_dict(torch.load(f"weights/{save_prefix}_best.pth"))
    _, test_acc, _, _ = evaluate(model, testloader, criterion, device)
    print(f"\nResNet-Attention Final — Val: {best_val_acc:.2f}%  Test: {test_acc:.2f}%")

    with open(f"results/history/history_{save_prefix}.json", "w") as f:
        json.dump({"history": history, "test_acc": test_acc, "val_acc": best_val_acc}, f)


if __name__ == "__main__":
    main()
