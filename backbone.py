import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import numpy as np


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()

        self.base_network = models.resnet50(weights=True)
        
        # for param in [*self.base_network.conv1.parameters(), 
        #               *self.base_network.bn1.parameters(),
        #               *self.base_network.layer1.parameters()]:
        #     param.requires_grad = False
        
        # 修改输入通道为4
        # self.base_network.conv1 = nn.Conv2d(
        #     in_channels=4,
        #     out_channels=64,
        #     kernel_size=7,
        #     stride=2,
        #     padding=3,
        #     bias=False
        # )
        
        # 修改全连接层输出为2类
        self.base_network.fc = nn.Linear(
            in_features=2048,
            out_features=256,
            bias=True,
        )

        self.img_proj = nn.Linear(
            in_features=2048,
            out_features=256,
            bias=True,
        )

    def forward(self, x):
        # 常规前向传播并自动保存最后一个卷积层的特征图
        x = self.base_network.conv1(x)
        x = self.base_network.bn1(x)
        x = self.base_network.relu(x)
        x = self.base_network.maxpool(x)

        x = self.base_network.layer1(x)
        x = self.base_network.layer2(x)
        x = self.base_network.layer3(x)
        x = self.base_network.layer4(x) # [1, 2048, 7, 7]

        img_emb = x.reshape(x.size(0), x.size(1), -1).permute(0, 2, 1) # [1, 49, 2048]
        img_emb = self.img_proj(img_emb) # [1, 49, 256]

        x_avg = self.base_network.avgpool(x) # [1, 2048, 1, 1]
        x_avg = torch.flatten(x_avg, 1) # [1, 2048]
        cls_token = self.base_network.fc(x_avg) # [1, 256]
            
        return cls_token, img_emb


# 测试代码
if __name__ == "__main__":
    # 模拟输入
    input_tensor = torch.randn(1, 3, 224, 224)
    
    # 初始化模块
    model = ResNet50()
    
    # 前向传播
    cls_token, img_token = model(input_tensor)
    print("cls_token形状:", cls_token.shape)
    print("img_token形状:", img_token.shape)