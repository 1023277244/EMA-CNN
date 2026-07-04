"""
Grad-CAM 对比: Baseline CNN vs EMA-ResNet
"""
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image

from src.model import BaseCNN, EMResNet
from src.utils import GradCAM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

num_classes = 6

# 加载模型
model_cnn = BaseCNN(num_classes=num_classes).to(device)
model_cnn.load_state_dict(torch.load("weights/baseline_cnn_best.pth", map_location=device))
model_cnn.eval()

model_em = EMResNet(num_classes=num_classes).to(device)
model_em.load_state_dict(torch.load("weights/best_model_final.pth", map_location=device))
model_em.eval()

# 目标层
target_cnn = model_cnn.layer3.block[0]    # BaseCNN 最后一层 Conv2d
target_em  = model_em.layer4[-1].conv2    # ResNet 最后一个 bottleneck 的 conv2

# 选图
test_dir = "./data/split/Test"
testset = ImageFolder(test_dir, transform=None)
sample_idx = 5
img_path, true_label = testset.samples[sample_idx]
print(f"Image: {img_path}")
print(f"True: {testset.classes[true_label]}")

orig_img = Image.open(img_path).convert('RGB')
input_tensor = transform(orig_img).unsqueeze(0).to(device)

# 生成热力图
grad_cam_cnn = GradCAM(model_cnn, target_cnn)
cam_cnn, pred_cnn = grad_cam_cnn(input_tensor)

grad_cam_em = GradCAM(model_em, target_em)
cam_em, pred_em = grad_cam_em(input_tensor)

print(f"BaseCNN pred: {testset.classes[pred_cnn]}")
print(f"EMResNet pred: {testset.classes[pred_em]}")

# 可视化
def make_overlay(img, cam):
    cam = cv2.resize(cam, (img.width, img.height))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * np.array(img) + 0.5 * heatmap).astype(np.uint8)
    return overlay

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(orig_img)
axes[0].set_title("Original Image"), axes[0].axis('off')
axes[1].imshow(make_overlay(orig_img, cam_cnn))
axes[1].set_title(f"Baseline CNN\npred: {testset.classes[pred_cnn]}"), axes[1].axis('off')
axes[2].imshow(make_overlay(orig_img, cam_em))
axes[2].set_title(f"EMA-CNN (Ours)\npred: {testset.classes[pred_em]}"), axes[2].axis('off')

plt.tight_layout()
plt.savefig("results/figures/gradcam_compare.png", dpi=150)
print("Saved: results/figures/gradcam_compare.png")
plt.show()
