#!/bin/bash
# how to use: source env.sh (in terminal)
# Trillium 原生环境: 退出 conda -> 加载集群 python -> virtualenv + computecanada 轮子
# (集群 python 不能和 miniconda 混用, 否则会出现 libze_loader / GLIBC 报错)

VENV=/scratch/alicezh/routing/trillium_env

# 1. 退出 conda (每次都要, 保证用的是集群 python 而不是 miniconda)
while [ -n "$CONDA_PREFIX" ]; do conda deactivate 2>/dev/null || break; done

# 2. 加载 Trillium 要求的 python (每次都要)
#    datasetsforecast 依赖 pyarrow. 集群不允许 pip 装 pyarrow, 必须在激活 venv 之前 load arrow.
#    arrow/18.1.0 是仍兼容 python/3.10 的最新版; 它会把 python 切到 3.11, 所以再 load 一次 3.10.
module load python/3.10
module load arrow/18.1.0
module load python/3.10

# 3. 首次运行: 建 virtualenv 并用 --no-index 从 cvmfs wheelhouse 装依赖
if [ ! -d "$VENV" ]; then
    echo ">> Creating trillium_env..."
    virtualenv --no-download "$VENV"
    source "$VENV/bin/activate"
    pip install --no-index --upgrade pip
    pip install --no-index numpy scipy pandas matplotlib statsmodels torch
else
    source "$VENV/bin/activate"
fi

# Nixtla 分层基准不在 cvmfs wheelhouse 里, 已装过就跳过
python -c "import datasetsforecast, hierarchicalforecast" >/dev/null 2>&1 || \
    pip install datasetsforecast hierarchicalforecast

# GDELT python 包不在 cvmfs wheelhouse 里, 已装过就跳过
python -c "import gdelt" >/dev/null 2>&1 || \
    pip install gdelt

echo ">> env ready: $(which python) ($(python --version 2>&1))"