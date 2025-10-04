'''
This is the test code of benign training and poisoned training under Blended Attack.
'''


import os
import sys

import numpy as np
# from torchinfo import summary

print(sys.path)
# 获取父级目录的路径
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 将父级目录添加到sys.path
sys.path.append(parent_dir)
print(parent_dir)

import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import Compose, ToTensor, PILToTensor, RandomHorizontalFlip, ColorJitter, RandomAffine
import torchvision.transforms as transforms
import core


global_seed = 666
deterministic = True
torch.manual_seed(global_seed)

#################################################################################

dataset = torchvision.datasets.CIFAR10

transform_train = Compose([
        ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261]),

])
transform_test = Compose([
        ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261]),
])

trainset = dataset('../data', train=True, transform=transform_train, download=True)

testset = dataset('../data', train=False, transform=transform_test, download=True)


#opencv BGR RGB
pattern = torch.zeros((3, 32, 32), dtype=torch.uint8)
pattern[0, 2:5, 2:5] = 0
pattern[1, 2:5, 2:5] = 255
pattern[2, 2:5, 2:5] = 255
weight = torch.zeros((3, 32, 32), dtype=torch.float32)
weight[0, 2:5, 2:5] = 1
weight[1, 2:5, 2:5] = 1
weight[2, 2:5, 2:5] = 1


badnet = core.BadNets(
    train_dataset=trainset,
    test_dataset=testset,
    model=core.models.ResNet(18),
    loss=nn.CrossEntropyLoss(),
    pattern=pattern,
    weight=weight,
    y_target=1,
    poisoned_rate=0.05,
    seed=global_seed,
    deterministic=deterministic
)
poisoned_train_dataset, poisoned_test_dataset = badnet.get_poisoned_dataset()


#################################################加载权重############################
model = core.models.ResNet(18)
print(model)

# 假设你的.pth文件名为 'model_weights.pth'
model_weights_path = 'ckpt_epoch_200.pth'

##移除'module.'前缀
def load_custom_state_dict(model, state_dict):
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k  # 移除'module.'前缀
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)

# 假设model是你的模型实例，checkpoint是加载的权重字典
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(model_weights_path,map_location=device)
load_custom_state_dict(model, checkpoint)
#################################################加载权重############################

# 初始化全局变量
clean_activate = np.empty((0, 512 * 5))


def hook_layer(module, input, output):
    global clean_activate

    # 使用不同尺度的最大池化
    out_pool4 = nn.MaxPool2d(4)(output)  # (batch_size, 512, 4, 4) -> (batch_size, 512, 1, 1)
    out_pool2 = nn.MaxPool2d(2)(output)  # (batch_size, 512, 4, 4) -> (batch_size, 512, 2, 2)

    # 扁平化操作
    out_pool4 = out_pool4.view(out_pool4.size(0), -1)  # (batch_size, 512)
    out_pool2 = out_pool2.view(out_pool2.size(0), -1)  # (batch_size, 512 * 4 = 2048)

    # 拼接结果
    out_combined = torch.cat([out_pool4, out_pool2], dim=1)  # (batch_size, 512 + 2048 = 2560)

    # 转换为numpy并存储
    clean_activate = np.vstack((clean_activate, out_combined.cpu().detach().numpy()))


# 注册钩子
hook_handle = model.layer4.register_forward_hook(hook_layer)
####################################设置钩子函数############################


###########------------模型验证，输出激活值，输出中毒激活值----------------############
print('Activate output:')
with torch.no_grad():
    test_loader = DataLoader(
        poisoned_test_dataset,
        batch_size=32,
        shuffle=False,
    )
    model.eval()

    predict_digits = []
    labels = []

    sum = 0
    correct = 0
    for batch in test_loader:
        batch_img, batch_label = batch
        # print(batch_img.shape)
        # print(batch_label.shape)
        batch_img = batch_img.to(device)
        batch_label = batch_label.to(device)
        batch_img = model(batch_img)

        batch_img = batch_img.cpu()
        predict_digits.append(batch_img)

        # 获取预测类别
        predicted = torch.argmax(batch_img, 1)

        # 计算正确的预测数量
        correct += torch.sum(predicted == batch_label)
        print(correct)
        sum += batch_img.shape[0]

    # 计算准确率
    accuracy = correct / sum
    print(f"ASR: {accuracy * 100:.2f}%")


# print(predict_digits)
np.save('x_poison_array', clean_activate)


# ###########------------模型验证，输出激活值，输出干净激活值----------------############
clean_activate = np.empty((0, 512*5))
print('Activate output:')
with torch.no_grad():
    test_loader = DataLoader(
        testset,
        batch_size=32,
        shuffle=False,
    )
    model.eval()

    predict_digits = []
    labels = []

    sum = 0
    correct = 0
    for batch in test_loader:
        batch_img, batch_label = batch
        batch_img = batch_img.to(device)
        batch_label = batch_label.to(device)
        batch_img = model(batch_img)

        batch_img = batch_img.cpu()
        predict_digits.append(batch_img)

        # 获取预测类别
        predicted = torch.argmax(batch_img, 1)

        # 计算正确的预测数量
        correct += torch.sum(predicted == batch_label)
        print(correct)
        sum += batch_img.shape[0]

    # 计算准确率
    accuracy = correct / sum
    print(f"Accuracy: {accuracy * 100:.2f}%")

# print(predict_digits)
np.save('x_clean_array', clean_activate)



hook_handle.remove()



