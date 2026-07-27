import torch
import torch.nn as nn
import torch.nn.functional as F
# import pytorch_lightning as pl
import numpy as np
# See: https://github.com/torrvision/focal_calibration/blob/main/Losses/focal_loss.py
class FocalLoss(nn.Module):
    def __init__(self, weight, gamma=4,  size_average=False):
        super(FocalLoss, self).__init__()
        self.weight = weight
        
        self.gamma = gamma
        
        self.size_average = size_average
        

    def forward(self, input, target):
        
        if input.dim() > 2:
            input = input.view(input.size(0), input.size(1), -1)  # N,C,H,W => N,C,H*W
            input = input.transpose(1, 2)  # N,C,H*W => N,H*W,C+
            input = input.contiguous().view(-1, input.size(2))  # N,H*W,C => N*H*W,C
    
        target = target.view(-1, 1)
        # print("target shape", target.shape)
        target = target.long()
        

        logpt = F.log_softmax(input)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = logpt.exp()

        if self.weight is not None:
            weight = self.weight[target.view(-1)]
            loss = -weight * (1 - pt) ** self.gamma * logpt
        else:
            loss = -1 * (1-pt) ** self.gamma *logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()