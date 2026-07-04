"""
一键实验: 全量训练 + 小样本对比 + 温度分析
"""
import time, json, os, sys, importlib
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from src.model import BaseCNN, ResNetSimpleAtt, EMResNet
from src.utils import evaluate
from train import train_baseline
from train import train_resnet_attention
from train import train_ema

plt.rcParams['font.size'] = 10

# 全量实验
FULL_EXPS = [
    ("train.train_baseline",         "Baseline CNN (no pretrain)"),
    ("train.train_resnet_attention", "ResNet+Att (pretrained, simple att)"),
    ("train.train_ema",              "EMA-ResNet (pretrained, emotion att + penalty)"),
]

# 小样本实验: (标签, 数据目录, ResNet+Att前缀, EMA前缀)
SMALL_EXPS = [
    ("20%", "./data/split_20", "small20_ra", "small20_ema"),
    ("40%", "./data/split_40", "small40_ra", "small40_ema"),
]


def run_training(module, desc, **kwargs):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    start = time.time()
    try:
        module.main(**kwargs)
        print(f"\n{desc} — done ({time.time()-start:.0f}s)")
        return True
    except Exception as e:
        print(f"\n{desc} — FAILED: {e}")
        return False


def eval_model(model_cls, weight_path, data_root):
    device = torch.device("cpu")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    testset = ImageFolder(f"{data_root}/Test", transform=transform)
    testloader = DataLoader(testset, batch_size=32, shuffle=False)
    model = model_cls(num_classes=6).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    _, acc, _, _ = evaluate(model, testloader, torch.nn.CrossEntropyLoss(), device)
    return acc


def plot_final(all_results, histories):
    """最终图表: 准确率 + 温度 对比"""
    sizes = list(all_results.keys())
    x = np.arange(len(sizes))
    w = 0.3

    ra_vals = [all_results[s]["ResNet+Att"] for s in sizes]
    ema_vals = [all_results[s]["EMA-ResNet"] for s in sizes]
    t3_vals, t4_vals = [], []
    for s in sizes:
        if s in histories and histories[s]:
            last = histories[s]["history"][-1]
            t3_vals.append(last.get("T3", 0))
            t4_vals.append(last.get("T4", 0))
        else:
            t3_vals.append(0); t4_vals.append(0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左: 准确率
    axes[0].bar(x - w/2, ra_vals, w, label='ResNet+Att (simple)', color='#66b3ff', edgecolor='black')
    axes[0].bar(x + w/2, ema_vals, w, label='EMA-ResNet (emotion+penalty)', color='#99ff99', edgecolor='black')
    for i, (rv, ev) in enumerate(zip(ra_vals, ema_vals)):
        axes[0].text(i - w/2, rv + 1, f"{rv:.1f}%", ha='center', fontsize=11, fontweight='bold')
        axes[0].text(i + w/2, ev + 1, f"{ev:.1f}%", ha='center', fontsize=11, fontweight='bold')
        gap = ev - rv
        axes[0].text(i, max(rv, ev) + 6, f"Δ={gap:.1f}%", ha='center', fontsize=10, color='red')
    axes[0].set_xticks(x); axes[0].set_xticklabels(sizes)
    axes[0].set_ylabel('Test Accuracy (%)'); axes[0].set_title('Accuracy: ResNet+Att vs EMA-ResNet')
    axes[0].legend(); axes[0].grid(axis='y', alpha=0.3); axes[0].set_ylim(0, 115)

    # 右: 温度趋势
    if any(t3_vals):
        axes[1].bar(x - w/2, t3_vals, w, label='T3 (layer3)', color='#ffaaaa', edgecolor='black')
        axes[1].bar(x + w/2, t4_vals, w, label='T4 (layer4)', color='#aaaaff', edgecolor='black')
        axes[1].axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='T=1 (baseline)')
        for i, (t3, t4) in enumerate(zip(t3_vals, t4_vals)):
            axes[1].text(i - w/2, t3 + 0.02, f"{t3:.3f}", ha='center', fontsize=10)
            axes[1].text(i + w/2, t4 + 0.02, f"{t4:.3f}", ha='center', fontsize=10)
        axes[1].set_xticks(x); axes[1].set_xticklabels(sizes)
        axes[1].set_ylabel('Temperature'); axes[1].set_title('Attention Temperature (T<1 = sharper focus)')
        axes[1].legend(); axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/figures/small_sample_comparison.png", dpi=150)
    print("Saved: results/figures/small_sample_comparison.png")


def main():
    print("=" * 60)
    print("  Full Experiment Pipeline")
    print("  Split: 60% Train / 20% Val / 20% Test")
    print("=" * 60)

    # ===== Phase 1: 全量训练 =====
    print(f"\n{'#'*60}")
    print("# Phase 1: Full Data Training (540 images)")
    print(f"{'#'*60}")

    for module_name, desc in FULL_EXPS:
        mod = importlib.import_module(module_name)
        run_training(mod, desc)

    # 全量评测
    print(f"\n{'='*60}")
    print("  Full Data Comparison")
    print(f"{'='*60}")
    from scripts import compare
    compare.main()

    # 获取全量准确率
    full_ra = eval_model(ResNetSimpleAtt, "weights/resnet_attention_best.pth", "./data/split")
    full_ema = eval_model(EMResNet, "weights/best_model_final.pth", "./data/split")

    # ===== Phase 2: 小样本训练 =====
    print(f"\n{'#'*60}")
    print("# Phase 2: Small-Sample Training")
    print(f"{'#'*60}")

    all_results = {}
    histories = {}

    for label, data_root, ra_prefix, ema_prefix in SMALL_EXPS:
        run_training(train_resnet_attention, f"ResNet+Att ({label})", data_root=data_root, save_prefix=ra_prefix)
        run_training(train_ema, f"EMA-ResNet ({label})", data_root=data_root, save_prefix=ema_prefix)

        ra_acc = eval_model(ResNetSimpleAtt, f"weights/{ra_prefix}_best.pth", data_root)
        ema_acc = eval_model(EMResNet, f"weights/{ema_prefix}_final.pth", data_root)
        all_results[label] = {"ResNet+Att": ra_acc, "EMA-ResNet": ema_acc}
        print(f"\n  {label}: ResNet+Att={ra_acc:.2f}%  EMA={ema_acc:.2f}%  Δ={ema_acc-ra_acc:.1f}%")

        hist_file = f"results/history/history_{ema_prefix}.json"
        if os.path.exists(hist_file):
            with open(hist_file) as f:
                histories[label] = json.load(f)

    # 加入全量结果
    all_results["100%"] = {"ResNet+Att": full_ra, "EMA-ResNet": full_ema}
    if os.path.exists("results/history/history_best_model.json"):
        with open("results/history/history_best_model.json") as f:
            histories["100%"] = json.load(f)

    # ===== Phase 3: 温度对比图 =====
    print(f"\n{'='*60}")
    print("  Temperature Comparison")
    print(f"{'='*60}")
    print(f"\n{'Data':<10} {'ResNet+Att':>12} {'EMA-ResNet':>12} {'Gain':>10}")
    print("-" * 47)
    for s in ["20%", "40%", "100%"]:
        if s in all_results:
            r = all_results[s]
            print(f"{s:<10} {r['ResNet+Att']:>11.2f}% {r['EMA-ResNet']:>11.2f}% "
                  f"{r['EMA-ResNet']-r['ResNet+Att']:>+9.1f}%")

    plot_final(all_results, histories)

    print("\nAll done. Charts: model_comparison.png, training_curves.png, "
          "confusion_matrices.png, per_class_f1.png, small_sample_comparison.png")


if __name__ == "__main__":
    main()
