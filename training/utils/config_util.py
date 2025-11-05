import json
import os
import importlib
import yaml

# 导入损失函数工具
from training.utils.loss_util import create_loss_function

# 导入工具模块
from training.utils.optimizer_util import create_optimizer


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_run_info(script_dir):
    """加载之前运行的信息"""
    run_info_path = os.path.join(script_dir, 'run_info.json')
    if os.path.exists(run_info_path):
        with open(run_info_path, 'r') as f:
            return json.load(f)
    return None


def save_run_info(script_dir, run_id, run_name, config):
    """保存运行信息"""
    run_info_path = os.path.join(script_dir, 'run_info.json')
    run_info = {
        'run_id': run_id,
        'run_name': run_name,
        'config': config
    }
    with open(run_info_path, 'w') as f:
        json.dump(run_info, f, indent=2)


def get_model(config):
    """
    从配置文件中动态加载模型
    
    参数:
    - config: 配置字典，包含arch部分
    
    返回值:
    - model: 加载的模型实例
    
    异常:
    - ValueError: 当模型文件不存在或无法加载时抛出
    """
    if 'arch' not in config or 'type' not in config['arch']:
        raise ValueError("配置文件中缺少 'arch.type' 字段")
    
    model_type = config['arch']['type']
    model_args = config['arch'].get('args', {})
    
    # 检查models目录下是否存在对应的模型文件
    model_filename = f"{model_type}.py"
    model_file_path = os.path.join(os.path.dirname(__file__), '..', 'models', model_filename)
    
    if not os.path.exists(model_file_path):
        raise ValueError(f"模型文件不存在: {model_file_path}")
    
    try:
        # 动态导入模型模块
        module_name = f"training.models.{model_type}"
        model_module = importlib.import_module(module_name)
        
        # 获取模型类
        model_class = getattr(model_module, model_type)
        
        # 创建模型实例
        model = model_class(**model_args)
        
        print(f"成功加载模型: {model_type}")
        return model
    except Exception as e:
        raise ValueError(f"加载模型 {model_type} 失败: {str(e)}")


def get_optimizer(model, config):
    """
    从配置文件中动态加载优化器（使用optimizer_util模块）
    
    参数:
    - model: 模型实例
    - config: 配置字典，包含optimizer部分
    
    返回值:
    - optimizer: 加载的优化器实例
    
    异常:
    - ValueError: 当优化器不存在或无法加载时抛出
    """
    if 'optimizer' not in config:
        raise ValueError("配置文件中缺少 'optimizer' 字段")
    
    # 使用新的optimizer_util模块创建优化器
    try:
        optimizer = create_optimizer(model, config['optimizer'])
        return optimizer
    except Exception as e:
        raise ValueError(f"加载优化器失败: {str(e)}")


# 损失函数相关代码已移至loss_util.py中

def get_loss_function(config, dataset=None):
    """
    从配置文件中动态加载损失函数
    
    参数:
    - config: 配置字典，包含loss部分
    - dataset: 可选，训练数据集对象，用于自动计算类别权重
    
    返回值:
    - criterion: 加载的损失函数实例
    
    异常:
    - ValueError: 当损失函数不存在或无法加载时抛出
    """
    if 'loss' not in config:
        raise ValueError("配置文件中缺少 'loss' 字段")
    
    loss_type = config['loss']
    loss_args = config.get('loss_args', {})
    
    # 使用loss_util中的create_loss_function创建损失函数
    # 如果提供了dataset且配置了自动权重计算，则会自动计算权重
    return create_loss_function(loss_type, loss_args, dataset)


from training.utils.scheduler_util import create_scheduler

def get_lr_scheduler(optimizer, config):
    """
    从配置文件中动态加载学习率调度器（使用scheduler_util模块）
    
    参数:
    - optimizer: 优化器实例
    - config: 配置字典，包含lr_scheduler部分
    
    返回值:
    - scheduler_manager: 调度器管理器实例
    
    异常:
    - ValueError: 当学习率调度器不存在或无法加载时抛出
    """
    # 使用新的scheduler_util模块创建调度器和管理器
    try:
        scheduler_manager, _ = create_scheduler(optimizer, config)
        return scheduler_manager
    except Exception as e:
        raise ValueError(f"加载学习率调度器失败: {str(e)}")
