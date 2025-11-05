import pandas as pd
import torch
import numpy as np
import os
import time
import wandb
from tqdm import tqdm
from training.utils.metrics_util import calculate_metrics
from training.utils.data_util import optimize_tensor_transfer, create_prefetcher
from training.utils.checkpoint_util import load_checkpoint, save_checkpoint
from training.utils.config_util import get_lr_scheduler


class Trainer:
    def __init__(self, model, criterion, optimizer, config, fold_id, load_checkpoint=False, scheduler=None):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.config = config
        self.fold_id = fold_id
        
        # 使用传入的scheduler或从配置中初始化学习率调度器管理器
        self.scheduler_manager = scheduler if scheduler is not None else get_lr_scheduler(optimizer, config)

        # 创建保存目录
        self.save_dir = os.path.join(config['trainer']['save_dir'], f'fold_{fold_id}')
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 如果不加载检查点，初始化学习率调度器状态，避免第一轮训练时的警告
        if not load_checkpoint and self.scheduler_manager is not None:
            self._adjust_scheduler_state(0)

        # 全局检查点目录
        self.global_checkpoint_dir = config['trainer']['save_dir']
        
        # 梯度累积步数
        self.gradient_accumulation_steps = config.get('trainer', {}).get('gradient_accumulation_steps', 1)

        # 设备配置
        if torch.cuda.is_available():
            # 单进程多GPU模式（DataParallel）
            gpu_count = torch.cuda.device_count()
            # 检查是否使用所有GPU
            if config['n_gpu'] == -1 or config['n_gpu'] > gpu_count:
                self.num_gpus = gpu_count
                print(f"使用所有可用GPU ({gpu_count}个)")
                # 多GPU训练时设置DataParallel
                if gpu_count > 1:
                    self.model = torch.nn.DataParallel(self.model)
            elif config['n_gpu'] > 0:
                self.num_gpus = config['n_gpu']
                print(f"使用指定数量的GPU: {self.num_gpus}个")
                # 多GPU训练时设置DataParallel
                if self.num_gpus > 1:
                    self.model = torch.nn.DataParallel(self.model)
            
            self.device = torch.device("cuda")
            current_gpu = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(current_gpu)
            print(f"使用设备: CUDA (当前GPU: {gpu_name})")
            print(f"CUDA 版本: {torch.version.cuda}")
        else:
            # CPU模式
            self.device = torch.device("cpu")
            self.num_gpus = 0
            print("使用设备: CPU")

        # 混合精度训练配置
        self.use_amp = config.get('use_amp', False)
        if self.use_amp and torch.cuda.is_available():
            # 检查是否支持混合精度训练
            if hasattr(torch.cuda.amp, 'GradScaler'):
                self.scaler = torch.cuda.amp.GradScaler()
                print(f"启用混合精度训练 (AMP)")
            else:
                self.use_amp = False
                print("当前PyTorch版本不支持混合精度训练，已禁用")
        else:
            self.scaler = None

        # 将模型移到设备
        self.model.to(self.device)
        if hasattr(self.criterion, 'to'):
            self.criterion.to(self.device)

        # 训练状态
        self.best_acc = 0.0
        self.best_f1 = 0.0
        self.best_kappa = 0.0
        self.best_loss = float('inf')  # 初始化为无穷大，因为loss越小越好
        self.best_cm = None
        self.best_per_class = None
        self.epoch = 0
        self.train_history = []
        
        # 早停相关参数
        self.early_stop = self.config['trainer'].get('early_stop', 0)  # 0表示不使用早停
        self.no_improvement_count = 0  # 记录没有改进的epoch数

        # 只有在明确要求时才加载检查点
        if load_checkpoint:
            self.load_checkpoint()

    def load_checkpoint(self):
        """加载全局检查点恢复训练"""
        epoch, best_acc, best_f1, best_kappa, best_cm, best_per_class, no_improvement_count, history, scaler_state, success = load_checkpoint(
            self.model, self.optimizer, self.config, self.fold_id, self.scaler
        )
        
        if success:
            self.epoch = epoch
            self.best_acc = best_acc
            self.best_f1 = best_f1
            self.best_kappa = best_kappa
            self.best_cm = best_cm
            self.best_per_class = best_per_class
            self.no_improvement_count = no_improvement_count
            self.train_history = history
            # 恢复scaler状态
            if scaler_state is not None and self.scaler is not None:
                self.scaler.load_state_dict(scaler_state)
            
            # 如果配置了学习率调度器管理器，恢复后需要调整到正确的epoch
            self._adjust_scheduler_state(epoch)
        else:
            # 对于新的训练折，初始化学习率调度器管理器状态
            self._adjust_scheduler_state(0)
        
        return success

    def save_checkpoint(self, is_best=False):
        """保存全局检查点"""
        # 获取scaler状态
        scaler_state = self.scaler.state_dict() if self.scaler is not None else None
        
        # 调用checkpoint_util中的save_checkpoint函数
        save_checkpoint(
            self.model,
            self.optimizer,
            self.config,
            self.fold_id,
            self.epoch,
            self.best_acc,
            self.best_f1,
            self.best_kappa,
            self.best_cm,
            self.best_per_class,
            self.no_improvement_count,
            self.train_history,
            is_best,
            scaler_state
        )

    def train_epoch(self, data_loader):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []


        start_time = time.time()
        
        # 创建预取器
        if self.use_amp and self.scaler is not None:
            prefetcher = create_prefetcher(data_loader, self.device)
            batch = prefetcher.next()
            i = 0
            with tqdm(total=len(data_loader), desc=f"Fold {self.fold_id} Epoch {self.epoch+1} Train") as pbar:
                while batch is not None:
                    data, target = batch
                    
                    self.optimizer.zero_grad()
                    
                    # 使用混合精度训练
                    with torch.cuda.amp.autocast():
                        output = self.model(data)
                        loss = self.criterion(output, target)
                    
                    # 梯度累积实现
                    if i % self.gradient_accumulation_steps == 0:
                        self.optimizer.zero_grad()
                    
                    # 缩放损失以适应梯度累积
                    loss = loss / self.gradient_accumulation_steps
                    self.scaler.scale(loss).backward()
                    
                    # 只有在累积了足够的梯度后才更新权重
                    if (i + 1) % self.gradient_accumulation_steps == 0 or (i + 1) == len(data_loader):
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        # 根据调度器类型，在每个batch后更新学习率
                        if self.scheduler_manager is not None and self.scheduler_manager.needs_batch_update():
                            self.scheduler_manager.step_batch()
                    
                    # 使用未缩放的损失值进行记录
                    total_loss += loss.item() * self.gradient_accumulation_steps  # 恢复原始损失值以便正确计算
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()

                    all_preds.extend(predicted.cpu().numpy())
                    all_targets.extend(target.cpu().numpy())
                    
                    pbar.update(1)
                    i += 1
                    batch = prefetcher.next()
        else:
            # 常规训练
            for i, batch in enumerate(tqdm(data_loader, desc=f"Fold {self.fold_id} Epoch {self.epoch+1} Train")):
                data, target = batch
                data = optimize_tensor_transfer(data.to(self.device))
                target = target.to(self.device)

                # 梯度累积实现
                if i % self.gradient_accumulation_steps == 0:
                    self.optimizer.zero_grad()
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                # 缩放损失以适应梯度累积
                loss = loss / self.gradient_accumulation_steps
                loss.backward()
                
                # 只有在累积了足够的梯度后才更新权重
                if (i + 1) % self.gradient_accumulation_steps == 0 or (i + 1) == len(data_loader):
                    # 确保optimizer.step()在scheduler.step()之前调用
                    self.optimizer.step()
                    # 根据调度器类型，在每个batch后更新学习率
                    if self.scheduler_manager is not None and self.scheduler_manager.needs_batch_update():
                        self.scheduler_manager.step_batch()

                # 确保在循环内部累加所有批次的数据
                total_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

        epoch_time = time.time() - start_time
        metrics = calculate_metrics(all_targets, all_preds)

        return {
            "loss": total_loss / len(data_loader),
            "accuracy": correct / total,
            "f1_score": metrics['overall']['f1_score'],
            "kappa": metrics['overall']['kappa'],
            "per_class_f1": metrics['per_class'],
            "time": epoch_time
        }

    def validate(self, data_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []

        start_time = time.time()
        
        if self.use_amp and self.scaler is not None:
            # 验证时也使用自动混合精度
            with torch.no_grad():
                prefetcher = create_prefetcher(data_loader, self.device)
                batch = prefetcher.next()
                with tqdm(total=len(data_loader), desc=f"Fold {self.fold_id} Epoch {self.epoch+1} Val") as pbar:
                    while batch is not None:
                        data, target = batch
                        
                        with torch.cuda.amp.autocast():
                            output = self.model(data)
                            loss = self.criterion(output, target)
                        
                        total_loss += loss.item()
                        _, predicted = output.max(1)
                        total += target.size(0)
                        correct += predicted.eq(target).sum().item()

                        all_preds.extend(predicted.cpu().numpy())
                        all_targets.extend(target.cpu().numpy())
                        
                        pbar.update(1)
                        batch = prefetcher.next()
        else:
            # 常规验证
            with torch.no_grad():
                # 增加轮次显示，格式为 Fold X Epoch Y Val
                for batch in tqdm(data_loader, desc=f"Fold {self.fold_id} Epoch {self.epoch+1} Val"):
                    data, target = batch
                    data = optimize_tensor_transfer(data.to(self.device))
                    target = target.to(self.device)

                    output = self.model(data)
                    loss = self.criterion(output, target)

                    # 确保在循环内部累加所有批次的数据
                    total_loss += loss.item()
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()

                    all_preds.extend(predicted.cpu().numpy())
                    all_targets.extend(target.cpu().numpy())

        epoch_time = time.time() - start_time
        metrics = calculate_metrics(all_targets, all_preds)

        return {
            "loss": total_loss / len(data_loader),
            "accuracy": correct / total,
            "f1_score": metrics['overall']['f1_score'],
            "kappa": metrics['overall']['kappa'],
            "per_class_f1": metrics['per_class'],
            "confusion_matrix": metrics['confusion_matrix'],
            "time": epoch_time,
            "y_true": all_targets,
            "y_pred": all_preds
        }

    def train(self, train_loader, val_loader):
        """完整训练过程"""

        for epoch in range(self.epoch, self.config['trainer']['epochs']):
            self.epoch = epoch
            print(f"\nEpoch {self.epoch + 1}/{self.config['trainer']['epochs']}")

            # 训练和验证
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)

            # 记录历史
            self.train_history.append({
                'train': train_metrics,
                'val': val_metrics
            })

            # 打印指标
            print(f"Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}, "
                  f"F1: {train_metrics['f1_score']:.4f}, Kappa: {train_metrics['kappa']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}, "
                  f"F1: {val_metrics['f1_score']:.4f}, Kappa: {val_metrics['kappa']:.4f}")

            # 记录到wandb - 创建一个完整的日志字典
            log_dict = {
                # 每个折的训练指标
                # f"fold_{self.fold_id}/train_loss": train_metrics['loss'],
                # f"fold_{self.fold_id}/train_acc": train_metrics['accuracy'],
                # f"fold_{self.fold_id}/train_f1": train_metrics['f1_score'],
                # f"fold_{self.fold_id}/train_kappa": train_metrics['kappa'],
                
                # 每个折的验证指标
                # f"fold_{self.fold_id}/val_f1": val_metrics['f1_score'],
                f"fold_{self.fold_id}/val_acc": val_metrics['accuracy'],
                f"fold_{self.fold_id}/val_loss": val_metrics['loss'],
                # f"fold_{self.fold_id}/val_kappa": val_metrics['kappa'],
                
                # 全局指标 - 当前折的轮次
                "final/epoch": epoch,
            }
            
            # 确定是否是最佳模型
            is_best = val_metrics['loss'] < self.best_loss
            
            # 在验证阶段结束后再保存检查点，确保验证过程完成
            self.save_checkpoint(is_best)

            # 记录到wandb
            # 添加当前学习率到日志
            if self.scheduler_manager is not None:
                current_lr = self.optimizer.param_groups[0]['lr']
                log_dict[f"fold_{self.fold_id}/learning_rate"] = current_lr
            # 记录到wandb
            wandb.log(log_dict)

            # 保存最佳模型参数
            if is_best:
                self.best_acc = val_metrics['accuracy']
                self.best_f1 = val_metrics['f1_score']
                self.best_kappa = val_metrics['kappa']
                self.best_loss = val_metrics['loss']
                self.best_cm = val_metrics['confusion_matrix']
                self.best_per_class = val_metrics['per_class_f1']
                print(f"New best model found! Loss: {self.best_loss:.4f}")
                # 重置早停计数器
                self.no_improvement_count = 0
            else:
                # 增加早停计数器
                self.no_improvement_count += 1
                if self.early_stop > 0:
                    print(f"No improvement for {self.no_improvement_count} epochs. Early stop at {self.early_stop}.")

            
            # 在epoch结束后更新学习率调度器
            if self.scheduler_manager is not None:
                # 验证后更新依赖验证指标的学习率调度器
                if self.scheduler_manager.needs_val_update():
                    # 检查是否使用ReduceLROnPlateau且mode为max
                    if (hasattr(self.scheduler_manager.scheduler, 'mode') and 
                        self.scheduler_manager.scheduler.mode == 'max'):
                        # 使用accuracy作为监控指标
                        self.scheduler_manager.step_val(val_metrics['accuracy'])
                        print(f"调度器监控指标: accuracy = {val_metrics['accuracy']:.4f}")
                    else:
                        # 默认使用loss作为监控指标
                        self.scheduler_manager.step_val(val_metrics['loss'])
                        print(f"调度器监控指标: loss = {val_metrics['loss']:.4f}")
                # 更新需要在epoch后更新的调度器
                elif self.scheduler_manager.needs_epoch_update():
                    self.scheduler_manager.step_epoch()
            
            # 检查早停条件
            if self.early_stop > 0 and self.no_improvement_count >= self.early_stop:
                print(f"Early stopping triggered after {self.early_stop} epochs without improvement.")
                break

        # 保存最终的评估结果
        self.save_results()
        return {
            'accuracy': self.best_acc,
            'f1_score': self.best_f1,
            'kappa': self.best_kappa,
            'per_class': self.best_per_class,
            'confusion_matrix': self.best_cm
        }




    def _adjust_scheduler_state(self, epoch):
        """调整学习率调度器状态，避免直接调用scheduler.step()导致的警告"""
        if self.scheduler_manager is not None:
            # 使用调度器管理器的方法来调整状态
            self.scheduler_manager.adjust_state(epoch)
            print(f"学习率调度器步数已设置到: {epoch}")

    def save_results(self):
        """保存实验结果到文件"""
        # 保存历史记录
        history_df = pd.DataFrame([
            {
                'epoch': i,
                'train_loss': h['train']['loss'],
                'train_acc': h['train']['accuracy'],
                'train_f1': h['train']['f1_score'],
                'train_kappa': h['train']['kappa'],
                'val_loss': h['val']['loss'],
                'val_acc': h['val']['accuracy'],
                'val_f1': h['val']['f1_score'],
                'val_kappa': h['val']['kappa']
            }
            for i, h in enumerate(self.train_history)
        ])
        history_df.to_csv(os.path.join(self.save_dir, 'history.csv'), index=False)

        # 保存最佳指标
        results = {
            'overall': {
                'accuracy': self.best_acc,
                'f1_score': self.best_f1,
                'kappa': self.best_kappa
            },
            'per_class': self.best_per_class
        }

        # 使用wandb的Scalar chart记录最终的MF1和ACC指标
        final_log_dict = {
            f"fold_{self.fold_id}/final/accuracy": self.best_acc,
            f"fold_{self.fold_id}/final/f1_score": self.best_f1,
            # 为了在多折实验中能够比较所有折的最终结果
            f"final/{self.fold_id}_accuracy": self.best_acc,
            f"final/{self.fold_id}_f1_score": self.best_f1
        }
        # 直接使用wandb.log记录最终指标
        wandb.log(final_log_dict)

        # 创建汇总的最终结果图表
        if self.fold_id == 0:  # 可以选择在最后一个折或特定折创建汇总图表
            # 这里可以添加更多图表自定义代码
            pass

        with open(os.path.join(self.save_dir, 'results.txt'), 'w') as f:
            f.write("Best Metrics:\n")
            f.write(f"Overall Accuracy: {results['overall']['accuracy']:.4f}\n")
            f.write(f"Overall F1 Score: {results['overall']['f1_score']:.4f}\n")
            f.write(f"Kappa: {results['overall']['kappa']:.4f}\n\n")
            f.write("Per Class F1 Scores:\n")
            for cls, score in results['per_class'].items():
                f.write(f"{cls}: {score:.4f}\n")

        # 保存混淆矩阵
        np.savetxt(os.path.join(self.save_dir, 'confusion_matrix.csv'),
                    self.best_cm, fmt='%d', delimiter=',')
