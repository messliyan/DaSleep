from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from glob import glob
import sys
import torch
from training.utils.data_util import optimize_dataloader_config
from training.utils.common_util import set_random_seed, split_files_by_kfold

class SleepDataset(Dataset):
    def __init__(self, file_list):
        self.data = []
        self.labels = []
        for file in file_list:
            npz = np.load(file)
            self.data.append(npz['x'])
            self.labels.append(npz['y'])
        self.data = np.concatenate(self.data, axis=0)
        self.labels = np.concatenate(self.labels, axis=0)

        # 如果已经是3D，但通道维度位置不对，调整维度顺序
        # 确保形状为 (样本数, 通道数, 序列长度)
        if self.data.shape[2] == 1:
            # 形状是 (样本数, 序列长度, 1)，需要转置为 (样本数, 1, 序列长度)
            self.data = self.data.transpose(0, 2, 1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.data[idx]),
            torch.LongTensor([self.labels[idx]])[0]
        )

def create_dataloaders(train_files, val_files, batch_size, num_workers=None, pin_memory=True):
    train_dataset = SleepDataset(train_files)
    val_dataset = SleepDataset(val_files)
    
    # 获取优化的DataLoader配置
    loader_config = optimize_dataloader_config(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"DataLoader configuration: batch_size={loader_config['batch_size']}, "
          f"num_workers={loader_config['num_workers']}, "
          f"pin_memory={loader_config['pin_memory']}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=loader_config['batch_size'],
        shuffle=True,
        num_workers=loader_config['num_workers'],
        pin_memory=loader_config['pin_memory'],
        # 优化：设置持久工作器以减少内存使用
        persistent_workers=True if loader_config['num_workers'] > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=loader_config['batch_size'],
        shuffle=False,
        num_workers=loader_config['num_workers'],
        pin_memory=loader_config['pin_memory'],
        persistent_workers=True if loader_config['num_workers'] > 0 else False
    )
    
    return train_loader, val_loader


# 新增 max_files 参数：限制总文件数；add_random 参数：是否随机选择文件（默认False取前N个）
def get_kfold_files(data_dir, n_folds, max_files=None, add_random=False):
    """获取K折交叉验证的数据文件列表"""
    # 设置随机种子，确保文件选择的可复现性
    set_random_seed(42)
    
    # 获取项目根目录 - 尝试从sys.path中找到包含'dataset'文件夹的目录
    project_root = None
    for path in sys.path:
        if os.path.exists(os.path.join(path, 'dataset')):
            project_root = path
            break    
    
    # 转换data_dir为绝对路径
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(project_root, data_dir.lstrip('./'))
    
    print(f"Using project root: {project_root}")  # 调试信息
    print(f"Using data directory: {data_dir}")  # 调试信息
    all_files = glob(os.path.join(data_dir, "*.npz"))
    print(f"Found {len(all_files)} files")  # 调试信息
    all_files.sort()  # 确保文件顺序固定

    # 限制文件数量
    if max_files is not None and max_files > 0:
        if add_random:
            # 随机选择 max_files 个文件（避免总是用前N个导致的数据偏差）
            import random  # 在这里局部导入以避免潜在的命名冲突
            all_files = random.sample(all_files, min(max_files, len(all_files)))
        else:
            # 取前 max_files 个文件
            all_files = all_files[:max_files]

    # 使用common_util中的split_files_by_kfold函数进行文件划分
    folds = split_files_by_kfold(all_files, k=n_folds, shuffle=True, seed=42)

    return folds
