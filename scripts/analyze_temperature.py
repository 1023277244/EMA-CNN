"""
验证 EMA 温度是否真正起作用 — 对比 sigmoid 原始权重 vs 温度调整后权重
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader

from src.model import EMResNet, ResNetSimpleAtt
from src.loss import GoalGapLoss
from src.utils import evaluate

plt.rcParams['font.size'] = 11

device = torch.device('cpu')

# 加载两个模型
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

testset = ImageFolder("./data/split/Test", transform=transform)
testloader = DataLoader(testset, batch_size=32, shuffle=False)
class_names = testset.classes

# ---- 1. 提取注意力权重 ----
def extract_ema_weights(model, loader):
    """从 EMA 模型中提取 softmax 前后的注意力权重"""
    model.eval()
    T3_raw, T3_temp, T4_raw, T4_temp = [], [], [], []
    T3_val, T4_val = model.att3.log_T.exp().item(), model.att4.log_T.exp().item()

    for imgs, _ in loader:
        imgs = imgs.to(device)
        b, c3, h3, w3 = None, 256, None, None

        with torch.no_grad():
            # Forward through the network manually to capture intermediate activations
            x = model.relu(model.bn1(model.conv1(imgs)))
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)

            # --- att3 ---
            b3, c3, h3, w3 = x.size()
            gap3 = x.mean(dim=[2, 3])
            raw3 = torch.sigmoid(model.att3.fc2(torch.relu(model.att3.fc1(gap3))))
            temp3 = raw3 ** T3_val
            T3_raw.append(raw3.cpu())
            T3_temp.append(temp3.cpu())

            # Continue forward
            x = x + x * temp3.view(b3, c3, 1, 1)
            x = model.layer4(x)

            # --- att4 ---
            b4, c4, h4, w4 = x.size()
            gap4 = x.mean(dim=[2, 3])
            raw4 = torch.sigmoid(model.att4.fc2(torch.relu(model.att4.fc1(gap4))))
            temp4 = raw4 ** T4_val
            T4_raw.append(raw4.cpu())
            T4_temp.append(temp4.cpu())

    return {
        'T3_raw': torch.cat(T3_raw), 'T3_temp': torch.cat(T3_temp), 'T3_val': T3_val,
        'T4_raw': torch.cat(T4_raw), 'T4_temp': torch.cat(T4_temp), 'T4_val': T4_val,
    }

def extract_simple_weights(model, loader):
    """从 SimpleAtt 模型中提取注意力权重（无温度，纯 sigmoid）"""
    model.eval()
    att3_w, att4_w = [], []

    for imgs, _ in loader:
        imgs = imgs.to(device)
        with torch.no_grad():
            x = model.relu(model.bn1(model.conv1(imgs)))
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)

            # att3
            b, c, h, w = x.size()
            gap = x.mean(dim=[2, 3])
            att_w = torch.sigmoid(model.att3.fc2(torch.relu(model.att3.fc1(gap))))
            att3_w.append(att_w.cpu())

            x = x * att_w.view(b, c, 1, 1)
            x = model.layer4(x)

            # att4
            b, c, h, w = x.size()
            gap = x.mean(dim=[2, 3])
            att_w = torch.sigmoid(model.att4.fc2(torch.relu(model.att4.fc1(gap))))
            att4_w.append(att_w.cpu())

    return {'att3': torch.cat(att3_w), 'att4': torch.cat(att4_w)}

print("Loading models...")
ema = EMResNet(num_classes=6, pretrained=True).to(device)
ema.load_state_dict(torch.load("weights/small40_ema_final.pth", map_location=device))
ema.eval()
print(f"  EMA-ResNet: T3={ema.att3.log_T.exp().item():.3f}, T4={ema.att4.log_T.exp().item():.3f}")

ra = ResNetSimpleAtt(num_classes=6, pretrained=True).to(device)
ra.load_state_dict(torch.load("weights/small40_ra_best.pth", map_location=device))
ra.eval()
print(f"  ResNet+Att: loaded")

print("Extracting attention weights...")
ema_w = extract_ema_weights(ema, testloader)
ra_w = extract_simple_weights(ra, testloader)

# ---- 2. 可视化 ----
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for row, (layer_name, ema_key_raw, ema_key_temp, ra_key) in enumerate([
    ("Layer3 (256 ch)", "T3_raw", "T3_temp", "att3"),
    ("Layer4 (512 ch)", "T4_raw", "T4_temp", "att4"),
]):
    t_val = ema_w[f"{ema_key_raw.split('_')[0]}_val"]

    # --- Col 1: 原始 sigmoid 权重分布 ---
    ax = axes[row][0]
    # Take mean attention weight per sample across channels
    ema_raw_mean = ema_w[ema_key_raw].mean(dim=1).numpy()
    simple_mean = ra_w[ra_key].mean(dim=1).numpy()
    ax.hist(ema_raw_mean, bins=30, alpha=0.6, label=f'EMA raw (sigmoid)', color='#66b3ff')
    ax.hist(simple_mean, bins=30, alpha=0.6, label=f'SimpleAtt (sigmoid)', color='#ff9999')
    ax.set_xlabel('Mean channel weight')
    ax.set_ylabel('Count')
    ax.set_title(f'{layer_name}: Raw Sigmoid Weights')
    ax.legend(fontsize=8)

    # --- Col 2: EMA 温度调制前后的权重散点图 ---
    ax = axes[row][1]
    # Pick first 256 samples max
    n_samples = min(256, ema_w[ema_key_raw].size(0))
    raw_flat = ema_w[ema_key_raw][:n_samples].flatten().numpy()
    temp_flat = ema_w[ema_key_temp][:n_samples].flatten().numpy()
    # Sample for scatter
    idx = np.random.choice(len(raw_flat), min(2000, len(raw_flat)), replace=False)
    ax.scatter(raw_flat[idx], temp_flat[idx], alpha=0.3, s=2, c='#3366cc')
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='T=1 (no change)')
    ax.set_xlabel('Sigmoid weight')
    ax.set_ylabel(f'After T^{{{t_val:.2f}}}')
    ax.set_title(f'{layer_name}: Temp Effect (T={t_val:.3f})')
    ax.legend(fontsize=8)

    # --- Col 3: 权重方差对比 ----
    ax = axes[row][2]
    # Per-sample std of attention weights (measure of "focus")
    ema_raw_std = ema_w[ema_key_raw].std(dim=1).numpy()
    ema_temp_std = ema_w[ema_key_temp].std(dim=1).numpy()
    simple_std = ra_w[ra_key].std(dim=1).numpy()

    positions = [1, 2, 3]
    bp = ax.boxplot([simple_std, ema_raw_std, ema_temp_std], positions=positions,
                     patch_artist=True, widths=0.5,
                     labels=['SimpleAtt\nsigmoid', 'EMA\nraw sigmoid', f'EMA\nsigmoid^{t_val:.2f}'])
    bp['boxes'][0].set_facecolor('#ff9999')
    bp['boxes'][1].set_facecolor('#66b3ff')
    bp['boxes'][2].set_facecolor('#3366cc')
    ax.set_ylabel('Per-sample channel weight std')
    ax.set_title(f'{layer_name}: Attention "Focus" (higher = sharper)')
    ax.grid(axis='y', alpha=0.3)

plt.suptitle(f'EMA Temperature Verification (40% data)\n'
             f'T3={ema_w["T3_val"]:.3f} (shallow, <1 → uniform)  |  '
             f'T4={ema_w["T4_val"]:.3f} (deep, >1 → focused)',
             fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig("results/figures/ema_temperature_analysis.png", dpi=150)
print("Saved: results/figures/ema_temperature_analysis.png")

# ---- 3. 数值分析 ----
print("\n" + "=" * 60)
print("  NUMERICAL ANALYSIS")
print("=" * 60)

for layer_name, ema_key_raw, ema_key_temp, ra_key in [
    ("Layer3", "T3_raw", "T3_temp", "att3"),
    ("Layer4", "T4_raw", "T4_temp", "att4"),
]:
    t = ema_w[f"{ema_key_raw.split('_')[0]}_val"]
    raw = ema_w[ema_key_raw]
    temp = ema_w[ema_key_temp]
    simple = ra_w[ra_key]

    print(f"\n--- {layer_name} (T={t:.3f}) ---")
    print(f"  SimpleAtt  mean weight: {simple.mean():.4f} ± {simple.std():.4f}")
    print(f"  EMA raw    mean weight: {raw.mean():.4f} ± {raw.std():.4f}")
    print(f"  EMA temp   mean weight: {temp.mean():.4f} ± {temp.std():.4f}")

    # 温度调制后标准差变化
    raw_std = raw.std(dim=1).mean().item()
    temp_std = temp.std(dim=1).mean().item()
    simple_std = simple.std(dim=1).mean().item()
    print(f"  Avg per-sample std: SimpleAtt={simple_std:.4f}  EMA_raw={raw_std:.4f}  EMA_temp={temp_std:.4f}")
    print(f"  Temp sharpening: std {raw_std:.4f} → {temp_std:.4f} ({(temp_std/raw_std - 1)*100:+.1f}%)")

    # 温度真正改变了什么？
    if t < 1:
        # T<1: 权重被压缩，差异缩小（更均匀）
        print(f"  T<1 → weights are COMPRESSED (more uniform, safer)")
    else:
        # T>1: 权重被放大，差异扩大（更锐利）
        high_weight_ratio_before = (raw.mean(dim=1) > 0.5).float().mean().item()
        high_weight_ratio_after = (temp.mean(dim=1) > 0.5).float().mean().item()
        print(f"  T>1 → weights are SHARPENED (more discriminative)")
        print(f"  High-weight channels (>0.5): {high_weight_ratio_before:.2%} → {high_weight_ratio_after:.2%}")

# ---- 4. 消融对比: 若 T=1 会怎样 ----
print("\n" + "=" * 60)
print("  ABLATION: What if T=1?")
print("=" * 60)
ema.load_state_dict(torch.load("weights/small40_ema_final.pth", map_location=device))
ema.eval()
# 临时冻结温度为1
original_T3 = ema.att3.log_T.data.clone()
original_T4 = ema.att4.log_T.data.clone()
ema.att3.log_T.data = torch.tensor(0.0)  # exp(0)=1
ema.att4.log_T.data = torch.tensor(0.0)

_, acc_t1, _, _ = evaluate(ema, testloader, torch.nn.CrossEntropyLoss(), device)

# 恢复
ema.att3.log_T.data = original_T3
ema.att4.log_T.data = original_T4
_, acc_learned, _, _ = evaluate(ema, testloader, torch.nn.CrossEntropyLoss(), device)

print(f"  EMA with T=1 (no temp):        Test Acc = {acc_t1:.2f}%")
print(f"  EMA with learned T (T3={original_T3.exp().item():.2f}, T4={original_T4.exp().item():.2f}):  Test Acc = {acc_learned:.2f}%")
print(f"  Temperature contribution:       Δ = {acc_learned - acc_t1:+.2f}%")

plt.show()
print("Done.")
