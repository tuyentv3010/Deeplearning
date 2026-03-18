import torch
import torch.nn as nn
import torch.nn.functional as F


class TestNet(nn.Module):
    def __init__(self):
        super(TestNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        #print(x.size())
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def _gaussian_kernel2d(kernel_size, sigma):
    axis = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    kernel = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel


class FixedGaussianBlur(nn.Module):
    def __init__(self, sigma):
        super().__init__()
        kernel_size = int(2 * round(3 * sigma) + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = _gaussian_kernel2d(kernel_size, sigma).view(1, 1, kernel_size, kernel_size)
        self.register_buffer("weight", kernel)
        self.padding = kernel_size // 2

    def forward(self, x):
        return F.conv2d(x, self.weight, stride=1, padding=self.padding)


class MultiScaleGrayConcat(nn.Module):
    def __init__(self, sigmas=(0.5, 0.7, 1.5)):
        super().__init__()
        self.blurs = nn.ModuleList([FixedGaussianBlur(sigma) for sigma in sigmas])

    def forward(self, x):
        gray = x.mean(dim=1, keepdim=True)
        blur_features = [blur(gray) for blur in self.blurs]
        return torch.cat([x] + blur_features, dim=1)


class DWSeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.depthwise_bn = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pointwise_bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.depthwise_bn(self.depthwise(x)))
        x = self.act(self.pointwise_bn(self.pointwise(x)))
        return x


class SketchNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.preprocess = MultiScaleGrayConcat(sigmas=(0.5, 0.7, 1.5))
        self.stem = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = DWSeparableBlock(64, 128, stride=2)
        self.stage2 = DWSeparableBlock(128, 256, stride=2)
        self.stage3 = DWSeparableBlock(256, 256, stride=1)
        self.head = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.preprocess(x)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        x = self.pool(x).flatten(1)
        x = self.fc(x)
        return x