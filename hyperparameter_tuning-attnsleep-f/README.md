# 睡眠分类模型超参数调优指南

本目录包含使用Weights & Biases (wandb)进行睡眠分类模型超参数调优的配置和脚本。

## 超参数调优概述

超参数调优是机器学习模型开发中的关键步骤，通过系统地搜索最佳参数组合，可以显著提高模型性能。本系统使用wandb的Sweep功能进行贝叶斯优化，自动搜索最优参数配置。

推荐方式
从小折数 小数据量实验用贝叶斯调优找到重要参数化、 固定其他非重要超参数（使用实验波动区间的平均值） 
然后满折数 全数据上用网格搜索寻找重要参数

核心停止标准：连续5-8轮，准确率波动≤1.5%且F1波动≤2% + 参数区间符合睡眠分期物理意义 + 性能显著高于随机基线
满足这三点时，区间既能支撑后续复杂模型的预实验，又能避免无效调优消耗——毕竟“大致可用”的核心是“能为复杂模型提供有效初始范围”，而非追求“绝对最优”。



## 文件结构

- `sweep_config.yaml`: wandb sweep配置文件，定义了搜索空间和优化策略
- `tuning.py`: 超参数调优执行脚本，负责从wandb接收参数并运行训练
- `wandb_sweep.sh`: 用于创建wandb sweep的shell脚本
- `run_agent.sh`: 用于启动wandb agent的shell脚本，支持GPU指定和参数配置
- `README.md`: 本指南文件

## 配置说明

`sweep_config.yaml`文件包含以下主要部分：

1. **program**: 指定执行脚本路径
2. **method**: 搜索方法，这里使用`bayes`(贝叶斯优化)
3. **metric**: 优化目标，这里是最大化`f1_score`
4. **parameters**: 定义超参数搜索空间
   - **模型架构参数**: `arch_args_hidden_dim` (32-128，整数均匀分布)
   - **数据加载器配置**: `data_loader_batch_size` (64-256，整数均匀分布)
   - **优化器配置**: `optimizer_type`、`optimizer_lr`、`optimizer_weight_decay`、`optimizer_momentum`
   - **训练器配置**: `trainer_epochs`、`trainer_early_stop`
   - **固定配置参数**: `num_folds`、`max_files`、`model_type`等固定值参数

数据查看
1、过滤到只剩百分之20实验
2、散点图查看重要参数的区间（x轴为重要参数，y轴为F1-Score或准确率）
3、查看F1-Score和准确率的变化趋势



## 使用步骤

### 1. 安装依赖

确保已安装所有必要的依赖包：

```bash
pip install -r requirements.txt
```

### 2. 初始化wandb

确保已登录wandb：

```bash
wandb login
```

### 3. 创建Sweep

使用提供的脚本创建新的sweep：

```bash
# 在hyperparameter_tuning目录下执行
sh wandb_sweep.sh
```

这个脚本会自动激活`sleepModel`环境并创建sweep，输出类似以下内容：

```
wandb: Creating sweep from: hyperparameter_tuning/sweep_config.yaml
wandb: Created sweep with ID: abc123
wandb: View sweep at: https://wandb.ai/username/project/sweeps/abc123
wandb: Run sweep agent with:
wandb agent username/project/abc123
```

### 4. 启动Sweep Agent


cd Jiabin/DAsleep/hyperparameter_tuning-attnsleep-f/
sh wandb_sweep.sh

cd Jiabin/DAsleep/hyperparameter_tuning-attnsleep-f/
sh run_agent.sh  messyanli7-messyanli/attenSleep_sweep_bayes_FLoss/gnkkvgtp -c 25 -g 3


使用提供的脚本启动sweep agent，可以指定GPU和实验数量：

```bash
# 基本用法 - 启动默认配置的agent
sh run_agent.sh <sweep-id>

# 指定GPU和实验数量
sh run_agent.sh <sweep-id> --count 20 --gpu 0

# 使用短选项
sh run_agent.sh <sweep-id> -c 20 -g 0

# 只指定GPU
sh run_agent.sh <sweep-id> -g 0

# 只指定实验数量
sh run_agent.sh <sweep-id> -c 20
```

这将开始超参数搜索过程，每个参数组合都会生成一个新的wandb运行。

### 5. 查看结果

在浏览器中打开输出的URL，查看实时的超参数调优结果和可视化。

## 调优结果解读

调优完成后，可以在wandb仪表板上查看以下内容：

1. **参数重要性**: 哪些超参数对模型性能影响最大
2. **参数交互**: 不同超参数之间的相互作用
3. **最佳配置**: 性能最好的参数组合
4. **训练曲线**: 各次运行的训练和验证指标曲线

## 自定义调优

要修改超参数搜索空间，可以编辑`sweep_config.yaml`文件：

- 添加新的超参数：在`parameters`部分添加新的参数定义
- 调整搜索范围：修改现有参数的`min`、`max`或`values`
- 更改搜索方法：将`method`从`bayes`更改为`grid`或`random`
- 调整优化目标：修改`metric`的`goal`和`name`

## 注意事项

1. 超参数调优可能需要较长时间，尤其是使用贝叶斯优化方法时
2. 确保有足够的计算资源，尤其是当同时运行多个agent时
3. 训练结果将保存在`hyperparameter_tuning/sweep_runs/{run_id}`目录中
4. 如果需要中断调优，可以停止agent，稍后使用相同的sweep ID重新启动
5. 脚本需要在支持bash的环境中运行（Windows下可使用Git Bash或WSL）
6. 确保脚本有执行权限：`chmod +x wandb_sweep.sh run_agent.sh`
7. `run_agent.sh`脚本会自动激活`sleepModel`环境，确保该环境已创建

## 扩展建议

1. 添加更多超参数到搜索空间，如模型层数、正则化系数等
2. 尝试不同的搜索方法，比较它们的效率和效果
3. 使用wandb的early stopping功能，提前终止表现不佳的运行
4. 结合交叉验证，获得更稳健的结果