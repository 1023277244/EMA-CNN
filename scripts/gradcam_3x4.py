"""
Grad-CAM 3×4 对比图: Baseline CNN / ResNet+SimpleAtt / EMA-ResNet × 4 samples
"""
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image
import sys
sys.path.insert(0, '.')
from src.model import BaseCNN, ResNetSimpleAtt, EMResNet
from src.utils import GradCAM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

num_classes = 6

# ---- Transforms ----
transform_cnn = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
transform_resnet = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ---- Load models ----
model_cnn = BaseCNN(num_classes=num_classes).to(device)
model_cnn.load_state_dict(torch.load("weights/baseline_cnn_best.pth", map_location=device))
model_cnn.eval()

model_sa = ResNetSimpleAtt(num_classes=num_classes).to(device)
model_sa.load_state_dict(torch.load("weights/resnet_attention_best.pth", map_location=device))
model_sa.eval()

model_ema = EMResNet(num_classes=num_classes).to(device)
model_ema.load_state_dict(torch.load("weights/best_model_final.pth", map_location=device))
model_ema.eval()

# ---- Target layers ----
target_cnn = model_cnn.layer3.block[0]            # last conv in BaseCNN
target_sa  = model_sa.layer4[-1].conv2            # last conv in ResNetSimpleAtt
target_ema = model_ema.layer4[-1].conv2           # last conv in EMResNet

# ---- Pick 4 test samples from different classes ----
test_dir = "./data/split/Test"
testset = ImageFolder(test_dir, transform=None)
class_names = testset.classes

# Pick one sample per class (first 4 classes, or any 4)
samples = []
for cls_idx in range(min(4, len(class_names))):
    for path, label in testset.samples:
        if label == cls_idx:
            samples.append((path, label))
            break

print(f"Selected {len(samples)} samples:")
for p, l in samples:
    print(f"  {class_names[l]}: {p}")

# ---- Generate Grad-CAM for each model × each sample ----
def make_overlay(orig_img, cam, target_size):
    cam = cv2.resize(cam, target_size)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * np.array(orig_img) + 0.5 * heatmap).astype(np.uint8)
    return overlay

rows = []  # [model_name, [overlays for 4 samples]]
for model, target, transform_fn, name in [
    (model_cnn,  target_cnn,  transform_cnn,  'Baseline CNN\n(no attention)'),
    (model_sa,   target_sa,   transform_resnet, 'ResNet+SimpleAtt\n(standard SE)'),
    (model_ema,  target_ema,  transform_resnet, 'EMA-ResNet\n(emotion attention)'),
]:
    row_imgs = []
    for img_path, true_label in samples:
        orig_img = Image.open(img_path).convert('RGB')
        input_tensor = transform_fn(orig_img).unsqueeze(0).to(device)

        grad_cam = GradCAM(model, target)
        cam, pred = grad_cam(input_tensor)

        target_size = (orig_img.width, orig_img.height)
        overlay = make_overlay(orig_img, cam, target_size)
        row_imgs.append((orig_img, overlay, pred))
    rows.append((name, row_imgs))

# ---- Plot 3×4 grid ----
fig, axes = plt.subplots(3, 4, figsize=(16, 11))

for i, (model_name, row_imgs) in enumerate(rows):
    for j, (orig_img, overlay, pred) in enumerate(row_imgs):
        ax = axes[i, j]
        ax.imshow(overlay)
        ax.axis('off')
        true_cls = class_names[samples[j][1]]
        pred_cls = class_names[pred]
        color = 'green' if pred == samples[j][1] else 'red'
        if j == 0:
            ax.set_title(f"{model_name}\nTrue: {true_cls} | Pred: {pred_cls}",
                        fontsize=10, fontweight='bold', color=color, loc='left')
        else:
            ax.set_title(f"True: {true_cls} | Pred: {pred_cls}",
                        fontsize=9, color=color)
    # Row label
    axes[i, 0].set_ylabel(model_name, fontsize=11, fontweight='bold', rotation=0,
                          labelpad=80, va='center')

plt.suptitle('Grad-CAM Comparison: Attention Focus Across Models', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig("results/figures/fig9_gradcam_comparison.png", dpi=200, bbox_inches='tight')
print("Saved: results/figures/fig9_gradcam_comparison.png")
plt.close()
