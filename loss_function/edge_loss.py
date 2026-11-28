import torch
import torch.nn as nn
from monai.networks.layers import GaussianFilter


class EdgeAwareDiceLoss(nn.Module):
    def __init__(self, sigma=1.0):
        super().__init__()
        self.gaussian = GaussianFilter(3, sigma=sigma)  # 3D高斯核

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W, D) 模型输出的logits（未归一化）
            target: (B, C, H, W, D) one-hot编码的标签
        """
        # 生成边界权重图（1.0表示非边界，>1.0表示边界）
        with torch.no_grad():
            smoothed_target = self.gaussian(target.float())
            edge_weights = 1.0 + torch.abs(target - smoothed_target) * 3  # 边界区域权重×3

        # 计算加权Dice
        pred = torch.softmax(pred, dim=1)
        intersection = torch.sum(edge_weights * pred * target, dim=[2, 3, 4])
        union = torch.sum(edge_weights * pred, dim=[2, 3, 4]) + torch.sum(edge_weights * target, dim=[2, 3, 4])

        dice_loss_per_class = 1 - (2 * intersection + 1e-6) / (union + 1e-6)  # (B, C)
        return dice_loss_per_class.mean()  # 对所有样本和类别取平均，返回标量