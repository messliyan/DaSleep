import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch.utils.data import DataLoader


class WeightedCrossEntropyLoss(nn.Module):
    """
    加权交叉熵损失函数，用于处理类别不平衡问题
    可以通过权重参数调整不同类别的重要性
    """
    def __init__(self, weight=None):
        super(WeightedCrossEntropyLoss, self).__init__()
        self.weight = torch.tensor(weight, dtype=torch.float) if weight is not None else None
    
    def forward(self, input, target):
        if self.weight is not None:
            # 确保权重在正确的设备上
            if self.weight.device != input.device:
                self.weight = self.weight.to(input.device)
        return F.cross_entropy(input, target, weight=self.weight)


def calc_class_weight(labels_count, mu=None):
    """
    基于训练集的类别分布计算类别权重，使用mu作为超参数
    
    参数:
    - labels_count: 每个类别的样本数列表
    - mu: 权重调整系数列表
    
    返回值:
    - class_weight: 类别权重列表
    """
    total = np.sum(labels_count)
    class_weight = dict()
    num_classes = len(labels_count)

    # 如果没有提供mu，则使用默认值
    if mu is None:
        factor = 1 / num_classes
        mu = [factor * 1.5, factor * 2, factor * 1.5, factor, factor * 1.5] # 这些配置仅适用于SLEEP-EDF-20数据集

    for key in range(num_classes):
        score = math.log(mu[key] * total / float(labels_count[key]))
        class_weight[key] = score if score > 1.0 else 1.0
        class_weight[key] = round(class_weight[key] * mu[key], 2)

    class_weight = [class_weight[i] for i in range(num_classes)]
    return class_weight


def calculate_class_weights(dataset, mu=None):
    """
    基于训练集的类别分布计算类别权重
    使用calc_class_weight函数，支持从配置文件读取mu参数
    
    参数:
    - dataset: 训练数据集对象
    - mu: 权重调整系数列表，可从配置文件传入
    
    返回值:
    - weights: 类别权重列表
    """
    # 收集所有标签
    all_labels = []
    for _, label in dataset:
        all_labels.append(label.item())
    
    # 统计每个类别的样本数
    labels_array = np.array(all_labels)
    unique_labels = np.unique(labels_array)
    num_classes = len(unique_labels)
    
    # 计算每个类别的权重
    class_counts = np.bincount(labels_array, minlength=num_classes)
    
    # 使用新的权重计算函数
    class_weights = calc_class_weight(class_counts, mu)
    
    print(f"计算得到的类别权重: {class_weights}")
    print(f"类别分布: {class_counts}")
    print(f"使用的mu参数: {mu}")
    return class_weights

def create_loss_function(loss_type, loss_args=None, dataset=None):
    """
    创建损失函数实例
    
    参数:
    - loss_type: 损失函数类型名称
    - loss_args: 损失函数的参数
    - dataset: 训练数据集对象，用于自动计算类别权重
    
    返回值:
    - criterion: 损失函数实例
    
    异常:
    - ValueError: 当损失函数不存在或无法加载时抛出
    """
    if loss_args is None:
        loss_args = {}
    
    # 检查是否需要自动计算类别权重
    if (loss_type == 'WeightedCrossEntropyLoss' and loss_args.get('weight') == 'auto' and dataset is not None) or \
       (loss_type == 'FocalLoss' and loss_args.get('alpha') == 'auto' and dataset is not None):
        print("正在基于训练集计算类别权重...")
        # 从loss_args中获取mu参数
        mu = loss_args.get('mu', None)
        class_weights = calculate_class_weights(dataset, mu)
        # 根据损失函数类型设置相应的参数
        if loss_type == 'WeightedCrossEntropyLoss':
            loss_args['weight'] = class_weights
        elif loss_type == 'FocalLoss':
            loss_args['alpha'] = class_weights
    
    try:
        # 检查自定义损失函数
        if loss_type == 'WeightedCrossEntropyLoss' or loss_type == 'FocalLoss':
            # 移除mu参数，因为这些损失函数不需要它
            loss_args_copy = loss_args.copy()
            if 'mu' in loss_args_copy:
                del loss_args_copy['mu']
            if loss_type == 'WeightedCrossEntropyLoss':
                criterion = WeightedCrossEntropyLoss(**loss_args_copy)
            else:  # FocalLoss
                criterion = FocalLoss(**loss_args_copy)
            print(f"成功加载自定义损失函数: {loss_type}")
            return criterion
        
        # 检查torch.nn中是否存在该损失函数
        elif hasattr(nn, loss_type):
            criterion_class = getattr(nn, loss_type)
            criterion = criterion_class(**loss_args)
            
            print(f"成功加载损失函数: {loss_type}")
            return criterion
        else:
            raise ValueError(f"PyTorch中不存在损失函数: {loss_type}")
    except Exception as e:
        raise ValueError(f"加载损失函数 {loss_type} 失败: {str(e)}")


class FocalLoss(nn.Module):
    """
    Focal Loss，用于处理类别不平衡问题
    减少容易分类的样本的权重，专注于难分类的样本
    
    参数:
    - alpha: 类别权重，用于类别不平衡
    - gamma: 聚焦参数，控制难易样本的权重调整程度
    """
    def __init__(self, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor(alpha, dtype=torch.float) if alpha is not None else None
        self.gamma = gamma
    
    def forward(self, input, target):
        if self.alpha is not None:
            # 确保权重在正确的设备上
            if self.alpha.device != input.device:
                self.alpha = self.alpha.to(input.device)
        ce_loss = F.cross_entropy(input, target, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class LabelSmoothingLoss(nn.Module):
    """
    标签平滑损失函数，用于防止模型过拟合
    
    参数:
    - classes: 类别数量
    - smoothing: 平滑系数，控制平滑程度
    - dim: 维度
    """
    def __init__(self, classes, smoothing=0.1, dim=-1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.dim = dim
    
    def forward(self, input, target):
        input = F.log_softmax(input, dim=self.dim)
        with torch.no_grad():
            # 创建平滑标签
            true_dist = torch.zeros_like(input)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * input, dim=self.dim))