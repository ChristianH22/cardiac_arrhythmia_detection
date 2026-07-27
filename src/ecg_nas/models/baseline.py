import torch
import torch.nn as nn
import torch.nn.functional as F

# ecgnas train --label-type multi-class --sample --normalize --num-folds 1 --device cuda 
# --leads 0 --leads 1 --leads 2 --leads 3 --leads 4 --model-params '{"in_channels":5, "num_classes":5}' --learning-rate 0.001 --model baseline --loss-function focal_loss --shuffle --batch-size 32 --optim
# izer adam

# Inverted Residual Block with Skip Connection
# XXX: Change this to handle PTB-XL instead of CIFAR-10
class Block(nn.Module):
    def __init__(self, in_planes, out_planes, expansion, stride, track_running_stats=True):
        super(Block, self).__init__()
        self.stride = stride

        planes = expansion * in_planes
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=1, stride=1, padding=0, bias=False)  # Pointwise
        self.bn1 = nn.BatchNorm1d(planes, track_running_stats=track_running_stats)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=stride, padding=1, groups=planes, bias=False)  # Depthwise
        self.bn2 = nn.BatchNorm1d(planes, track_running_stats=track_running_stats)
        self.conv3 = nn.Conv1d(planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False)  # Pointwise
        self.bn3 = nn.BatchNorm1d(out_planes, track_running_stats=track_running_stats) # try layer normalization

        # Skip Connection
        self.shortcut = nn.Sequential()
        if stride == 1 and in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm1d(out_planes, track_running_stats=track_running_stats),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))

        # Linear Layer
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x) if self.stride==1 else out
        return out

# This trains slowwwww!
class MobileNetV2(nn.Module):
    # (expansion, out channels, num_blocks, stride)
    cfg = [(1,  16, 1, 1),
           (6,  24, 2, 1),   # My laptop can't handle this!
           (6,  32, 3, 2),
           (6,  64, 4, 2),
           (6,  96, 3, 1),
           (6, 160, 3, 2)]
        #    (6,  24, 1, 1),
        #    (6,  32, 1, 2),
        #    (6,  64, 1, 2),
        #    (6,  96, 1, 1),
        #    (6, 160, 1, 2),
        #    (6, 320, 1, 1)]

    def __init__(self, in_channels, num_classes=5, activation=F.mish, track_running_stats=True):
        super(MobileNetV2, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False)      # Expand
        self.bn1 = nn.BatchNorm1d(32, track_running_stats=track_running_stats)
        self.layers = self._make_layers(in_planes=32, track_running_stats=track_running_stats)
        self.conv2 = nn.Conv1d(160, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm1d(1280, track_running_stats=track_running_stats)
        self.linear = nn.Linear(1280, num_classes)
        self.activation = activation

    def _make_layers(self, in_planes, track_running_stats):
        layers = []
        for expansion, out_planes, num_blocks, stride in self.cfg:
            strides = [stride] + [1]*(num_blocks-1)
            for stride in strides:
                layers.append(Block(in_planes, out_planes, expansion, stride, track_running_stats=track_running_stats))
                in_planes = out_planes
        return nn.Sequential(*layers)

    def forward(self, x):
        # if x.dim() == 1:
        #     x = x.unsqueeze(0).unsqueeze(0)
        # elif x.dim() == 2:
        #     x = x.unsqueeze(0)
        out = self.activation(self.bn1(self.conv1(x)))
        out = self.layers(out)
        out = self.activation(self.bn2(self.conv2(out)))
        # out = F.avg_pool1d(out, 4)
        out = F.adaptive_avg_pool1d(out, 1)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        probas = F.softmax(out, dim=1)
        return out, probas