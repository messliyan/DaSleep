#!/bin/bash

# 显式初始化conda（关键步骤）
# 注意：替换为你的conda安装路径下的conda.sh位置
source ~/ZYD/python/anaconda3/etc/profile.d/conda.sh  # 若用anaconda
# wandb sweep 创建脚本
# 功能：激活环境并创建wandb sweep

# 环境名称
CONDA_ENV_NAME="sleepModel"

# 配置文件路径
SWEEP_CONFIG_PATH=$(dirname "$0")/sweep_config.yaml

echo "正在激活conda环境: ${CONDA_ENV_NAME}"
echo "正在创建wandb sweep..."

# 执行sweep创建命令
conda activate ${CONDA_ENV_NAME} && wandb sweep ${SWEEP_CONFIG_PATH}