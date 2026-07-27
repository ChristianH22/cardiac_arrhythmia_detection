import torch
import torch.nn as nn
import torch.nn.functional as F
# import pytorch_lightning as pl
import numpy as np

# Repackaged from: https://github.com/vandit15/Class-balanced-loss-pytorch
# Blog: https://medium.com/@vandit_15/handling-class-imbalanced-data-using-a-loss-specifically-made-for-it-6e58fd65ffab

"""Pytorch implementation of Class-Balanced-Loss
   Reference: "Class-Balanced Loss Based on Effective Number of Samples"
   Authors: Yin Cui and
               Menglin Jia and
               Tsung Yi Lin and
               Yang Song and
               Serge J. Belongie
   https://arxiv.org/abs/1901.05555, CVPR'19.
"""

class ClassBalancedLoss(nn.Module):
    def __init__(self, samples_per_cls, no_of_classes, beta, gamma, loss_type="focal"):
        super(ClassBalancedLoss, self).__init__()
        self.samples_per_cls = samples_per_cls
        self.no_of_classes = no_of_classes
        self.beta = beta
        self.gamma = gamma
        self.loss_type = loss_type
        self.effective_num = 1.0 - np.power(self.beta, self.samples_per_cls)
        self.weights = (1.0 - self.beta) / np.array(self.effective_num)
        self.weights = self.weights / np.sum(self.weights) * self.no_of_classes

    def _focal_loss(self, labels, logits, alpha):
        """
        Compute the focal loss between `logits` and the ground truth `labels`.
        Focal loss = -alpha_t * (1-pt)^gamma * log(pt)
        """
        BCLoss = F.binary_cross_entropy_with_logits(
            input=logits, target=labels, reduction="none"
        )

        if self.gamma == 0.0:
            modulator = 1.0
        else:
            modulator = torch.exp(
                -self.gamma * labels * logits
                - self.gamma * torch.log(1 + torch.exp(-1.0 * logits))
            )

        loss = modulator * BCLoss
        weighted_loss = alpha * loss
        focal_loss = torch.sum(weighted_loss)

        focal_loss /= torch.sum(labels)
        return focal_loss

    def forward(self, labels, logits):
        """
        Compute the Class Balanced Loss between `logits` and the ground truth `labels`.
        """
        labels_one_hot = F.one_hot(labels, self.no_of_classes).float()
        weights = torch.tensor(self.weights).float()
        weights = weights.unsqueeze(0)
        weights = weights.repeat(labels_one_hot.shape[0], 1) * labels_one_hot
        weights = weights.sum(1)
        weights = weights.unsqueeze(1)
        weights = weights.repeat(1, self.no_of_classes)

        if self.loss_type == "focal":
            cb_loss = self._focal_loss(labels_one_hot, logits, weights)
        elif self.loss_type == "sigmoid":
            cb_loss = F.binary_cross_entropy_with_logits(
                input=logits, target=labels_one_hot, weight=weights
            )
        elif self.loss_type == "softmax":
            pred = logits.softmax(dim=1)
            cb_loss = F.binary_cross_entropy(
                input=pred, target=labels_one_hot, weight=weights
            )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return cb_loss