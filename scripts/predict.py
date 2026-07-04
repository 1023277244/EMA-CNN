"""
单图预测 + Grad-CAM 热力图
"""
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from src.model import EMResNet
from src.utils import GradCAM

IMAGE_PATH = "image.png"
WEIGHTS_PATH = "weights/best_model_final.pth"
NUM_CLASSES = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    'Moon_jellyfish', 'barrel_jellyfish', 'blue_jellyfish',
    'compass_jellyfish', 'lions_mane_jellyfish', 'mauve_stinger_jellyfish'
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 加载模型
model = EMResNet(num_classes=NUM_CLASSES).to(DEVICE)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.eval()
print(f"Model loaded: {WEIGHTS_PATH}")

# 加载图片
pil_img = Image.open(IMAGE_PATH).convert('RGB')
input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

# 预测
with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)
    pred_idx = torch.argmax(probs, dim=1).item()
    confidence = probs[0, pred_idx].item()

pred_name = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else f"class_{pred_idx}"
print(f"Prediction: {pred_name}  Confidence: {confidence:.4f}")

# Grad-CAM
target_layer = model.layer4[-1].conv2
grad_cam = GradCAM(model, target_layer)
cam, _ = grad_cam(input_tensor, class_idx=pred_idx)

# 反归一化
mean = np.array([0.485, 0.456, 0.406])
std  = np.array([0.229, 0.224, 0.225])
img_np = input_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
img_np = np.clip(img_np * std + mean, 0, 1)

# 生成热力图叠加
h, w = img_np.shape[:2]
cam_resized = cv2.resize(cam, (w, h))
heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
overlay = np.clip(0.6 * img_np + 0.4 * heatmap / 255.0, 0, 1)

# 可视化
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img_np)
axes[0].set_title("Original Image"), axes[0].axis('off')
axes[1].imshow(heatmap)
axes[1].set_title("Grad-CAM Heatmap"), axes[1].axis('off')
axes[2].imshow(overlay)
axes[2].set_title(f"Pred: {pred_name}\nConf: {confidence:.3f}"), axes[2].axis('off')

plt.tight_layout()
plt.savefig("results/figures/prediction_result.png", dpi=150)
print("Saved: results/figures/prediction_result.png")
plt.show()
