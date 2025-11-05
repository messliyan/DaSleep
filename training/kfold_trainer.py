import pandas as pd
import os
import time

import torch
import wandb
import numpy as np
from training.data_loader import get_kfold_files, create_dataloaders
from training.trainer import Trainer
from training.utils.data_util import enable_benchmark_cudnn
from training.utils.config_util import get_model, get_optimizer, get_loss_function, get_lr_scheduler
from training.utils.checkpoint_util import check_global_checkpoint, delete_global_checkpoint, is_fold_completed
from training.utils.common_util import set_random_seed
from training.data_loader import SleepDataset
    

def train_fold(config, fold_id, train_files, val_files, load_checkpoint=False):
    """训练单个折"""
    # 检查该折是否已经完成
    if is_fold_completed(config, fold_id):
        print(f"Fold {fold_id + 1} already completed, skipping...")
        # 从保存的结果文件中加载结果
        fold_dir = os.path.join(config['trainer']['save_dir'], f'fold_{fold_id}')
        results_file = os.path.join(fold_dir, 'results.txt')
        
        # 解析results.txt文件获取指标
        with open(results_file, 'r') as f:
            lines = f.readlines()
            
        # 提取总体指标
        accuracy = float(lines[1].split(': ')[1].strip())
        f1_score = float(lines[2].split(': ')[1].strip())
        kappa = float(lines[3].split(': ')[1].strip())
        
        # 提取每个类别的F1分数
        per_class = {}
        for line in lines[6:]:  # 从第7行开始是每个类别的F1分数
            if ':' in line:
                parts = line.split(':')
                class_name = parts[0].strip()
                score = float(parts[1].strip())
                per_class[class_name] = score
        
        fold_results = {
            'accuracy': accuracy,
            'f1_score': f1_score,
            'kappa': kappa,
            'per_class': per_class
        }
        
        # 加载混淆矩阵
        cm_file = os.path.join(fold_dir, 'confusion_matrix.csv')
        if os.path.exists(cm_file):
            fold_results['confusion_matrix'] = np.loadtxt(cm_file, delimiter=',')
        
        return fold_results

    # 创建数据加载器
    # 从配置中获取pin_memory设置，如果没有设置则默认为True（或根据CUDA可用性）
    pin_memory = config['data_loader'].get('pin_memory', torch.cuda.is_available())
    
  
    # 创建训练数据集，用于计算类别权重
    train_dataset = SleepDataset(train_files)
    
    # 创建数据加载器
    train_loader, val_loader = create_dataloaders(
        train_files,
        val_files,
        config['data_loader']['batch_size'],
        pin_memory=pin_memory
    )

    # 初始化模型、损失函数、优化器和学习率调度器
    try:
        model = get_model(config)
        # 传递训练数据集以支持自动计算类别权重
        criterion = get_loss_function(config, dataset=train_dataset)
        optimizer = get_optimizer(model, config)
        scheduler = get_lr_scheduler(optimizer, config)
    except ValueError as e:
        print(f"初始化组件失败: {e}")
        raise

    # 训练 - 修正参数顺序，scheduler应该是最后一个参数
    
    trainer = Trainer(
        model, 
        criterion, 
        optimizer, 
        config, 
        fold_id, 
        load_checkpoint=load_checkpoint, 
        scheduler=scheduler
    )
    fold_results = trainer.train(train_loader, val_loader)
    print(f"Fold {fold_id + 1} Best Accuracy: {fold_results['accuracy']:.4f}")
    print(f"Fold {fold_id + 1} Best F1: {fold_results['f1_score']:.4f}")
    print(f"Fold {fold_id + 1} Best Kappa: {fold_results['kappa']:.4f}")

    return fold_results


def save_overall_results(config, fold_results, total_time):
    """保存K折交叉验证的总体结果"""
    # 计算总体结果
    print("\n===== K-Fold Cross Validation Results =====")
    overall_metrics = {
        'accuracy': np.mean([f['accuracy'] for f in fold_results]),
        'accuracy_std': np.std([f['accuracy'] for f in fold_results]),
        'f1_score': np.mean([f['f1_score'] for f in fold_results]),
        'f1_std': np.std([f['f1_score'] for f in fold_results]),
        'kappa': np.mean([f['kappa'] for f in fold_results]),
        'kappa_std': np.std([f['kappa'] for f in fold_results])
    }

    # 计算每个类别的平均F1
    classes = fold_results[0]['per_class'].keys()
    per_class_avg = {
        cls: np.mean([f['per_class'][cls] for f in fold_results])
        for cls in classes
    }
    per_class_std = {
        cls: np.std([f['per_class'][cls] for f in fold_results])
        for cls in classes
    }

    # 打印总体结果
    print(f"Mean Accuracy: {overall_metrics['accuracy']:.4f} ± {overall_metrics['accuracy_std']:.4f}")
    print(f"Mean F1 Score: {overall_metrics['f1_score']:.4f} ± {overall_metrics['f1_std']:.4f}")
    print(f"Mean Kappa: {overall_metrics['kappa']:.4f} ± {overall_metrics['kappa_std']:.4f}")
    print("\nPer Class Mean F1 Scores:")
    for cls in classes:
        print(f"{cls}: {per_class_avg[cls]:.4f} ± {per_class_std[cls]:.4f}")

    # # 创建总体结果表格
    # overall_data = [
    #     ["Accuracy", overall_metrics['accuracy'], overall_metrics['accuracy_std']],
    #     ["F1 Score", overall_metrics['f1_score'], overall_metrics['f1_std']],
    #     ["Kappa", overall_metrics['kappa'], overall_metrics['kappa_std']]
    # ]
    # overall_table = wandb.Table(data=overall_data, columns=["Metric", "Mean", "Std"])
    #
    # # 记录总体结果表格，直接使用wandb.log
    # wandb.log({"final/metrics": overall_table})
    #
    # # 创建每个类别的平均F1表格
    # per_class_overall_data = [[cls, per_class_avg[cls], per_class_std[cls]] for cls in classes]
    # per_class_overall_table = wandb.Table(data=per_class_overall_data, columns=["Class", "Mean F1", "Std F1"])
    #
    # # 记录每个类别的F1分数表格，直接使用wandb.log
    # wandb.log({"final/per_class_f1": per_class_overall_table})

    # 同时记录总体指标的标量值，直接使用wandb.log
    wandb.log({
        "final/mean_accuracy": overall_metrics['accuracy'],
        "final/mean_f1": overall_metrics['f1_score'],
        "final/mean_kappa": overall_metrics['kappa']
    })

    # 保存所有折的结果到CSV
    results_dir = os.path.join(config['trainer']['save_dir'])
    os.makedirs(results_dir, exist_ok=True)

    # 保存每个折的详细结果
    fold_df = pd.DataFrame([
        {
            'fold': i,
            'accuracy': f['accuracy'],
            'f1_score': f['f1_score'],
            'kappa': f['kappa'],
            **f['per_class']
        }
        for i, f in enumerate(fold_results)
    ])
    fold_df.to_csv(os.path.join(results_dir, 'all_folds_results.csv'), index=False)

    # 保存总体结果
    overall_df = pd.DataFrame([{
        'mean_accuracy': overall_metrics['accuracy'],
        'accuracy_std': overall_metrics['accuracy_std'],
        'mean_f1': overall_metrics['f1_score'],
        'f1_std': overall_metrics['f1_std'],
        'mean_kappa': overall_metrics['kappa'],
        'kappa_std': overall_metrics['kappa_std'], **{f'{cls}_mean': per_class_avg[cls] for cls in classes},
        **{f'{cls}_std': per_class_std[cls] for cls in classes},
        'total_time': total_time
    }])
    overall_df.to_csv(os.path.join(results_dir, 'overall_results.csv'), index=False)



def main(config):
    # 设置随机种子，确保实验可复现
    # 可以从配置中获取种子值，如果没有则使用默认值42
    seed = config.get('random_seed', 42)
    set_random_seed(seed)

    # 启用cuDNN基准测试（如果输入大小固定）
    if config.get('enable_cudnn_benchmark', False):
        enable_benchmark_cudnn()

    # 获取K折数据：新增传递 max_files 和 add_random 参数
    folds = get_kfold_files(
        config['data_loader']['data_dir'],
        config['data_loader']['num_folds'],
        max_files=config['data_loader'].get('max_files'),  # 从配置读取限制数量
        add_random=config['data_loader'].get('add_random', False)  # 是否随机选择
    )

    # 存储各折结果
    fold_results = []
    start_time = time.time()

    # 创建表格来存储所有折叠的结果
    fold_metrics_table = wandb.Table(columns=["Fold", "Accuracy", "F1 Score", "Kappa"])
    
    # 检查全局检查点，确定从哪个折开始
    start_fold, _ = check_global_checkpoint(config)
    start_idx = start_fold if start_fold is not None else 0
    
    for fold_id in range(start_idx, len(folds)):
        train_files, val_files = folds[fold_id]
        print(f"\n===== Fold {fold_id + 1}/{config['data_loader']['num_folds']} =====")
        
        # 对于恢复的折，需要加载检查点
        load_checkpoint = (fold_id == start_fold and start_fold is not None)
        results = train_fold(config, fold_id, train_files, val_files, load_checkpoint=load_checkpoint)
        fold_results.append(results)

        # 将每个折的结果添加到表格中
        fold_metrics_table.add_data(fold_id + 1, results['accuracy'], results['f1_score'], results['kappa'])

    # 所有折完成后记录表格，直接使用wandb.log
    wandb.log({"final/fold_metrics_summary": fold_metrics_table})


    # 计算总时间
    total_time = time.time() - start_time
    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"\nTotal training time: {int(hours):02d}:{int(minutes):02d}:{seconds:.2f}")

    # 保存总体结果
    save_overall_results(config, fold_results, total_time)

    # 训练完成后删除全局检查点
    delete_global_checkpoint(config)

    # 完成wandb运行
    wandb.finish()
