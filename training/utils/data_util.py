import torch
import multiprocessing
from torch.utils.data import DataLoader, Dataset


def get_optimal_num_workers():
    """
    根据系统CPU核心数自动选择最优的工作进程数
    返回: 推荐的工作进程数
    """
    try:
        # 获取可用的CPU核心数
        cpu_count = multiprocessing.cpu_count()
        # 对于数据加载，通常使用CPU核心数的一半到全部
        # 避免与训练过程争夺过多资源
        optimal_workers = max(1, min(cpu_count // 2, 8))  # 最小1，最大8
        return optimal_workers
    except Exception:
        # 如果获取失败，返回默认值
        return 4

def enable_memory_pinning(dataloader, pin_memory=True):
    """
    启用或禁用数据加载器的内存固定
    参数:
        dataloader: 数据加载器实例
        pin_memory: 是否启用内存固定
    返回:
        配置后的dataloader
    """
    if hasattr(dataloader, 'pin_memory'):
        dataloader.pin_memory = pin_memory
    return dataloader

def optimize_dataloader_config(batch_size=None, num_workers=None, pin_memory=True):
    """
    优化数据加载器配置
    参数:
        batch_size: 批次大小
        num_workers: 工作进程数
        pin_memory: 是否启用内存固定
    返回:
        优化后的配置字典
    """
    if num_workers is None:
        num_workers = get_optimal_num_workers()
    
    return {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': pin_memory
    }

# 数据预取和传输优化
class DataPrefetcher:
    """
    数据预取器，加速数据加载过程
    在处理当前批次数据的同时预加载下一批次
    """
    def __init__(self, loader, device):
        self.loader = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream() if 'cuda' in str(device) else None
        self.preload()
    
    def preload(self):
        """
        预加载下一批次数据
        """
        try:
            self.next_batch = next(self.loader)
        except StopIteration:
            self.next_batch = None
            return
        
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                # 异步将数据转移到GPU
                self.next_batch = tuple(
                    item.to(self.device, non_blocking=True) if isinstance(item, torch.Tensor) else item
                    for item in self.next_batch
                )
        else:
            # CPU或其他设备
            self.next_batch = tuple(
                item.to(self.device) if isinstance(item, torch.Tensor) else item
                for item in self.next_batch
            )
    
    def next(self):
        """
        获取下一批次数据并预加载新批次
        返回:
            数据批次
        """
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        
        batch = self.next_batch
        self.preload()
        return batch
    
    def __iter__(self):
        """
        使预取器可迭代
        """
        batch = self.next()
        while batch is not None:
            yield batch
            batch = self.next()

def create_prefetcher(loader, device):
    """
    创建数据预取器，在处理当前批次时预加载下一批次
    参数:
        loader: 数据加载器
        device: 目标设备
    返回:
        预取器实例
    """
    return DataPrefetcher(loader, device)

def optimize_tensor_transfer(tensor):
    """
    优化张量传输，确保张量以内存连续的方式存储，提高GPU传输效率
    
    参数:
        tensor: 输入张量
    
    返回:
        优化后的张量
    """
    if isinstance(tensor, torch.Tensor) and not tensor.is_contiguous():
        return tensor.contiguous()
    return tensor

# cuDNN优化功能
def enable_benchmark_cudnn():
    """
    启用cuDNN基准测试模式，为固定大小的输入加速卷积操作
    注意：只有输入大小固定时才应使用此函数
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        print("CUDNN benchmark mode enabled")
        return True
    return False

def disable_benchmark_cudnn():
    """
    禁用cuDNN基准测试模式
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        return True
    return False