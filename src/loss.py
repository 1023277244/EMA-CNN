"""
损失函数: GoalGapLoss (focal loss 变体) + LabelSmoothingCrossEntropy
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GoalGapLoss(nn.Module):
    """带动态 gamma 的 focal loss 变体，对难样本施加更大惩罚"""
    def __init__(self, gamma=2.0, alpha=1.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        pt = probs.gather(1, targets.unsqueeze(1)).view(-1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).view(-1)

        delta = 1 - pt
        dynamic_gamma = self.gamma + self.alpha * delta.detach()
        dynamic_gamma = torch.clamp(dynamic_gamma, 1.0, 3.0)

        loss = -(1 - pt) ** dynamic_gamma * log_pt
        return loss.mean()


class LabelSmoothingCE(nn.Module):
    """带 label smoothing 的交叉熵损失"""
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        n_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=1)

        with torch.no_grad():
            smooth_labels = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            smooth_labels.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        return (-smooth_labels * log_probs).sum(dim=1).mean()


# =========================
# 测试
# =========================
if __name__ == '__main__':
    logits = torch.randn(4, 10)
    targets = torch.tensor([0, 1, 2, 3])

    loss1 = GoalGapLoss()(logits, targets)
    loss2 = LabelSmoothingCE()(logits, targets)
    loss3 = nn.CrossEntropyLoss()(logits, targets)

    print(f"GoalGapLoss:          {loss1.item():.4f}")
    print(f"LabelSmoothingCE:     {loss2.item():.4f}")
    print(f"CrossEntropyLoss:     {loss3.item():.4f}")
