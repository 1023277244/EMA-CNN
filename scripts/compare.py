"""
多模型对比评测 — 纯 PyTorch + matplotlib
"""
import json, os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from src.model import BaseCNN, ResNetSimpleAtt, EMResNet
from src.utils import evaluate

plt.rcParams['font.size'] = 10

MODEL_COLORS = {
    'Baseline CNN':    '#ff9999',
    'ResNet+Att':      '#66b3ff',
    'EMA-ResNet':      '#99ff99',
}


def confusion_matrix_np(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_training_curves(histories):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, hist in histories.items():
        epochs = [h['epoch'] for h in hist['history']]
        val_acc = [h['val_acc'] for h in hist['history']]
        val_loss = [h['val_loss'] for h in hist['history']]
        c = MODEL_COLORS.get(name, '#333')
        axes[0].plot(epochs, val_acc, 'o-', color=c, label=name, markersize=2)
        axes[1].plot(epochs, val_loss, 'o-', color=c, label=name, markersize=2)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Val Accuracy (%)')
    axes[0].set_title('Validation Accuracy'); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Val Loss')
    axes[1].set_title('Validation Loss'); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/figures/training_curves.png", dpi=150)
    plt.close()
    print("Saved: results/figures/training_curves.png")


def plot_confusion_matrices(all_cms, class_names):
    n_models = len(all_cms)
    cols = 3
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.5 * rows))
    if rows == 1:
        axes = [axes]
    axes_flat = [ax for row in (axes if isinstance(axes[0], np.ndarray) else [axes]) for ax in row]

    for ax, (name, cm) in zip(axes_flat, all_cms.items()):
        im = ax.imshow(cm, cmap='Blues', vmin=0)
        n = len(class_names)
        acc = cm.diagonal().sum() / cm.sum() * 100
        for i in range(n):
            for j in range(n):
                ax.text(j, i, cm[i, j], ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
        ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(range(n)); ax.set_yticklabels(class_names, fontsize=7)
        ax.set_title(f"{name}\nAcc: {acc:.1f}%", fontsize=10)
    for ax in axes_flat[len(all_cms):]:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig("results/figures/confusion_matrices.png", dpi=150)
    plt.close()
    print("Saved: results/figures/confusion_matrices.png")


def plot_per_class_f1(all_preds, all_labels, class_names):
    def calc_f1(y_true, y_pred, n_classes):
        cm = confusion_matrix_np(y_true, y_pred, n_classes)
        f1s = []
        for i in range(n_classes):
            tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
            prec = tp / (tp + fp) if tp + fp > 0 else 0
            rec = tp / (tp + fn) if tp + fn > 0 else 0
            f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0)
        return f1s

    n_models = len(all_preds)
    n = len(class_names)
    w = 0.8 / n_models
    x = np.arange(n)

    fig, ax = plt.subplots(figsize=(14, 5))
    for idx, (name, preds) in enumerate(all_preds.items()):
        f1s = calc_f1(all_labels[name], preds, n)
        ax.bar(x + idx * w - w * (n_models - 1) / 2, f1s, w,
               label=name, color=MODEL_COLORS.get(name, '#333'), edgecolor='black')
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha='right')
    ax.set_ylabel('F1 Score'); ax.set_title('Per-Class F1 Score Comparison')
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig("results/figures/per_class_f1.png", dpi=150)
    plt.close()
    print("Saved: results/figures/per_class_f1.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    testset = ImageFolder("./data/split/Test", transform=transform)
    testloader = DataLoader(testset, batch_size=32, shuffle=False)
    class_names = testset.classes
    n_classes = len(class_names)
    print(f"Test: {len(testset)} samples, {n_classes} classes: {class_names}")

    models_info = [
        ("Baseline CNN",    BaseCNN(n_classes),            "weights/baseline_cnn_best.pth"),
        ("ResNet+Att",      ResNetSimpleAtt(n_classes),    "weights/resnet_attention_best.pth"),
        ("EMA-ResNet",      EMResNet(n_classes),           "weights/best_model_final.pth"),
    ]

    results, all_preds, all_labels, all_cms = {}, {}, {}, {}
    for name, model_cls, path in models_info:
        try:
            model = model_cls.to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            _, acc, preds, labels = evaluate(model, testloader, torch.nn.CrossEntropyLoss(), device)
            results[name] = acc
            all_preds[name] = preds
            all_labels[name] = labels
            all_cms[name] = confusion_matrix_np(labels, preds, n_classes)
            print(f"  {name:20s}: {acc:.2f}%")
        except Exception as e:
            print(f"  [SKIP] {name}: {e}")
            results[name] = None

    valid = {k: v for k, v in results.items() if v is not None}
    if not valid:
        print("No models loaded."); return

    # ---- 1. 柱状图 ----
    names = list(valid.keys())
    values = list(valid.values())
    bar_colors = [MODEL_COLORS.get(n, '#999') for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=bar_colors, edgecolor='black')
    ax.set_ylabel("Accuracy (%)"); ax.set_title("Model Accuracy Comparison")
    ax.set_ylim(0, 110); ax.grid(axis='y', linestyle='--', alpha=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.1f}%", ha='center', fontsize=11, fontweight='bold')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig("results/figures/model_comparison.png", dpi=150)
    plt.close()
    print("Saved: results/figures/model_comparison.png")

    # ---- 2. 训练曲线 ----
    history_map = {
        "Baseline CNN":  "results/history/history_baseline.json",
        "ResNet+Att":    "results/history/history_resnet_attention.json",
        "EMA-ResNet":    "results/history/history_best_model.json",
    }
    histories = {}
    for name, fname in history_map.items():
        if os.path.exists(fname):
            with open(fname) as f:
                histories[name] = json.load(f)
    if histories:
        plot_training_curves(histories)

    # ---- 3. 混淆矩阵 ----
    if len(all_cms) >= 1:
        plot_confusion_matrices(all_cms, class_names)

    # ---- 4. per-class F1 ----
    if len(all_preds) >= 1:
        plot_per_class_f1(all_preds, all_labels, class_names)

    # ---- 5. 终端报告 ----
    best_name = max(valid, key=valid.get)
    print(f"\n{'='*60}")
    print(f"  Best: {best_name}  ({valid[best_name]:.2f}%)")
    print(f"{'='*60}")

    # 分组对比
    print(f"\n{'Model':<20} {'Accuracy':>10}  Group")
    print("-" * 45)
    for name in names:
        if name == 'Baseline CNN':
            grp = '(no pretrain, no attention)'
        elif name == 'ResNet+Att':
            grp = '(pretrained + simple att)'
        elif name == 'EMA-ResNet':
            grp = '(pretrained + emotion att + penalty)'
        else:
            grp = ''
        m = " <--" if name == best_name else ""
        print(f"{name:<20} {valid[name]:>9.2f}%{m}  {grp}")

    if best_name in all_cms:
        cm = all_cms[best_name]
        print(f"\n=== Confusion Matrix: {best_name} ===")
        header = "        " + "".join(f"{n:>6}" for n in class_names)
        print(header)
        for i, name in enumerate(class_names):
            row = "".join(f"{cm[i,j]:>6}" for j in range(n_classes))
            print(f"{name:<8}{row}")

        print(f"\n=== Per-Class: {best_name} ===")
        print(f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        print("-" * 57)
        for i, name in enumerate(class_names):
            tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
            prec = tp / (tp + fp) if tp + fp > 0 else 0
            rec  = tp / (tp + fn) if tp + fn > 0 else 0
            f1   = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
            print(f"{name:<25} {prec:>10.2f} {rec:>10.2f} {f1:>10.2f}")


if __name__ == "__main__":
    main()
