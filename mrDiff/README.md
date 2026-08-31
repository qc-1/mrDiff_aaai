# mr-Diff 复现指南

本仓库用于复现 ICLR 2024 论文 **Multi-Resolution Diffusion Models for Time Series Forecasting**（mr-Diff）。

> 面向后续 agent：先读本文，再读 `data/README.md` 了解数据集细节。

---

## 1. 快速开始

```bash
# 环境
source /root/miniconda3/etc/profile.d/conda.sh
conda activate timediff

# 必须在 mrDiff 目录下运行（代码使用 ../datasets 相对路径）
cd /root/mrDiff/mrDiff

# 示例：ETTh1 单变量训练
python -u iclr24_main_default.py \
  --dataset ETTh1 \
  --features S \
  --seq_len 336 \
  --label_len 336 \
  --pred_len 168 \
  --smoothed_factors 5 25 51 \
  --train_epochs 200 \
  --batch_size 64 \
  --learning_rate 0.001 \
  --gpu 0 \
  --patience 10 \
  --tag paper_etth1
```

训练结束后会自动测试，指标写入 `result.txt`，模型与可视化保存在 `checkpoints/`。

---

## 2. 目录结构

```
/root/mrDiff/
├── mrDiff/                          # 本仓库（代码 + 真实数据）
│   ├── iclr24_main_default.py       # 训练入口
│   ├── exp/exp_main.py              # 训练/测试逻辑
│   ├── data/                        # 真实数据存放处
│   ├── logs/                        # 训练日志
│   ├── logs/grid/{L,S,M}/           # 网格搜索日志
│   ├── results/                     # grid_search.csv + grid_summary.md
│   ├── scripts/                     # 训练/网格搜索脚本
│   ├── checkpoints/                 # 模型 checkpoint + 可视化 png
│   └── result.txt                   # 测试结果汇总
│
└── datasets/                        # 路径适配层（软链，供代码读取）
    ├── SCINet_timeseries/ETT-data/ETT/
    ├── prediction/data_autoformer/
    └── prediction/data_depts/
```

**关键约定**

- 真实数据在 `mrDiff/data/`
- 代码从 `mrDiff/` 运行时读取 `../datasets/...`
- 不要改 `iclr24_main_default.py` 里的路径，优先维护 `datasets/` 软链

---

## 3. 环境

| 项 | 说明 |
|----|------|
| Conda 环境 | `timediff` |
| Python 包 | 见 `requirements.txt`（另需 PyTorch + CUDA） |
| GPU | 单卡 `--gpu 0`；网格搜索可用 `--workers 3` 并行（见第 10 节） |

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 4. 九个数据集（论文 Appendix B）

| 论文名 | `--dataset` | 文件位置 | 维度×长度 | pred_len |
|--------|-------------|----------|-----------|----------|
| ETTh1 | `ETTh1` | `data/ETT-small/ETTh1.csv` | 7×17420 | 168 |
| ETTm1 | `ETTm1` | `data/ETT-small/ETTm1.csv` | 7×69680 | 192 |
| Electricity | `autoformer_ECL` | `data/electricity/electricity.csv` | 321×26304 | 168 |
| Traffic | `autoformer_traffic` | `data/traffic/traffic.csv` | 862×17544 | 168 |
| Weather | `autoformer_weather` | `data/weather/weather.csv` | 21×52696 | 672 |
| Exchange | `autoformer_exchange` | `data/exchange_rate/exchange_rate.csv` | 8×7588 | 14 |
| Wind | `autoformer_wind` | `data/wind/wind.csv` | 7×48673 | 192 |
| Caiso | `caiso` | `data/caiso/caiso_20130101_20210630.csv` | 10×74472 | 720 |
| NorPool | `production` | `data/nordpool/production.csv` | 18×70128 | 720 |

- 单变量实验：`--features S`
- 多变量实验：`--features M`，Caiso/NorPool 用 `caiso_m` / `production_m`
- Wind 数据来自 PaddleSpatial，`target` 列已重命名为 `wind_power`

### 数据来源

| 来源 | 数据集 |
|------|--------|
| HuggingFace `thuml/Time-Series-Library` | ETT / Electricity / Traffic / Weather / Exchange |
| PaddleSpatial | Wind |
| DEPTS Google Drive（`DEPTS_data.zip`） | Caiso / NorPool |

---

## 5. 软链检查（agent 必做）

在 `mrDiff/` 下运行前，确认以下路径可读：

```bash
ls ../datasets/SCINet_timeseries/ETT-data/ETT/ETTh1.csv
ls ../datasets/prediction/data_autoformer/electricity/electricity.csv
ls ../datasets/prediction/data_depts/caiso/caiso_20130101_20210630.csv
ls ../datasets/prediction/data_depts/nordpool/production.csv
```

若软链丢失，从 `mrDiff/data/` 重建，例如：

```bash
mkdir -p /root/mrDiff/datasets/SCINet_timeseries/ETT-data/ETT
mkdir -p /root/mrDiff/datasets/prediction/data_autoformer
mkdir -p /root/mrDiff/datasets/prediction/data_depts

ln -sfn /root/mrDiff/mrDiff/data/ETT-small/ETTh1.csv \
  /root/mrDiff/datasets/SCINet_timeseries/ETT-data/ETT/ETTh1.csv
ln -sfn /root/mrDiff/mrDiff/data/ETT-small/ETTm1.csv \
  /root/mrDiff/datasets/SCINet_timeseries/ETT-data/ETT/ETTm1.csv
ln -sfn /root/mrDiff/mrDiff/data/electricity \
  /root/mrDiff/datasets/prediction/data_autoformer/electricity
ln -sfn /root/mrDiff/mrDiff/data/traffic \
  /root/mrDiff/datasets/prediction/data_autoformer/traffic
ln -sfn /root/mrDiff/mrDiff/data/weather \
  /root/mrDiff/datasets/prediction/data_autoformer/weather
ln -sfn /root/mrDiff/mrDiff/data/exchange_rate \
  /root/mrDiff/datasets/prediction/data_autoformer/exchange_rate
ln -sfn /root/mrDiff/mrDiff/data/wind \
  /root/mrDiff/datasets/prediction/data_autoformer/wind
ln -sfn /root/mrDiff/mrDiff/data/caiso \
  /root/mrDiff/datasets/prediction/data_depts/caiso
ln -sfn /root/mrDiff/mrDiff/data/nordpool \
  /root/mrDiff/datasets/prediction/data_depts/nordpool
```

---

## 6. 已修复的代码问题

复现过程中已 patch，后续 agent 一般无需再改：

| 文件 | 问题 | 修复 |
|------|------|------|
| `data_process/etth_dataloader.py` | pandas 2.x 不支持 `.drop(..., 1)` | 改为 `.drop(..., axis=1)` |
| `utils/tools.py` | NumPy 2.x 移除 `np.Inf` | 改为 `np.inf` |
| `exp/exp_main.py` | 测试阶段 `inputx = np.array(inputx)` 因 batch 不等长崩溃 | 改为 `np.concatenate` |
| `exp/exp_basic.py` | 多 GPU 子进程设置 `CUDA_VISIBLE_DEVICES` 后仍用物理 GPU id 加载 checkpoint，导致 `torch.cuda.device_count() is 1` 报错 | 子进程内部统一使用 `cuda:0` |
| `scripts/run_grid_search.py` | 原脚本 `--workers` 只能压到同一张 GPU，且 checkpoint 目录存在但无 test MAE 时会误跳过 | 增加 `--gpus 4,5,6,7` 轮询物理卡；仅日志有 test MAE 时才 skip |
| `models_diffusion/DDPM.py` 等 | ASR/ASG 研究分支需要在不破坏原 mr-Diff 的前提下扩展 spectral guidance | 新增 `--use_asr`, `--num_refine`, `--use_asr_v3`, `--use_asg`, `--lambda_gate` 等开关；默认仍兼容原路径 |
| `exp/exp_main.py` | Caiso/NorPool 等大 test 集保存 `pred.npy/true.npy/png` 容易打满磁盘 | 新增 `--save_test_artifacts`，v4 runner 默认关闭大体积测试产物，仅保留 metrics/log/gate weights |

---

## 7. 论文默认超参

除 `pred_len` 外，九个数据集共用：

```
--features S
--seq_len 336
--label_len 336
--smoothed_factors 5 25 51
--train_epochs 200
--batch_size 64
--learning_rate 0.001
--patience 10
--gpu 0
```

**OOM 时**：Weather（672）、Caiso/NorPool（720）可降 `--batch_size` 到 32 或 16。

### 各数据集训练命令模板

```bash
# ETTm1
python -u iclr24_main_default.py --dataset ETTm1 --features S --pred_len 192 --tag paper_ettm1 [其余同上]

# Electricity
python -u iclr24_main_default.py --dataset autoformer_ECL --features S --pred_len 168 --tag paper_ecl [其余同上]

# Traffic
python -u iclr24_main_default.py --dataset autoformer_traffic --features S --pred_len 168 --tag paper_traffic [其余同上]

# Weather
python -u iclr24_main_default.py --dataset autoformer_weather --features S --pred_len 672 --tag paper_weather [其余同上]

# Exchange
python -u iclr24_main_default.py --dataset autoformer_exchange --features S --pred_len 14 --tag paper_exchange [其余同上]

# Wind
python -u iclr24_main_default.py --dataset autoformer_wind --features S --pred_len 192 --tag paper_wind [其余同上]

# Caiso（建议 batch_size 32）
python -u iclr24_main_default.py --dataset caiso --features S --pred_len 720 --batch_size 32 --tag paper_caiso [其余同上]

# NorPool
python -u iclr24_main_default.py --dataset production --features S --pred_len 720 --batch_size 32 --tag paper_nordpool [其余同上]
```

### 后台训练 + 日志

```bash
mkdir -p logs
nohup env PYTHONUNBUFFERED=1 python -u iclr24_main_default.py \
  ... > logs/<name>_train.log 2>&1 &
tail -f logs/<name>_train.log
```

---

## 8. 当前进度（截至 2026-07-21）

### 8.1 基线训练（共享默认超参 L=336, S=[5,25,51]）

**9/9 完成**（单变量 `--features S`，论文 pred_len）

| 数据集 | tag | pred_len | MAE | 论文 MAE | 日志 |
|--------|-----|----------|-----|----------|------|
| ETTh1 | `paper_etth1` | 168 | 0.225 | 0.196 | `logs/etth1_train.log` |
| ETTm1 | `paper_ettm1` | 192 | 0.173 | 0.149 | `logs/paper_ettm1_train.log` |
| Electricity | `paper_ecl` | 168 | 0.411 | 0.332 | `logs/paper_ecl_train.log` |
| Traffic | `paper_traffic` | 168 | 0.249 | 0.197 | `logs/paper_traffic_train.log` |
| Weather | `paper_weather` | 672 | 0.114 | 0.032 | `logs/paper_weather_train.log` |
| Exchange | `paper_exchange` | 14 | 0.110 | 0.094 | `logs/paper_exchange_train.log` |
| Wind | `paper_wind` | 192 | 1.293 | 1.168 | `logs/paper_wind_train.log` |
| Caiso | `paper_caiso` | 720 | 0.253 | 0.212 | `logs/paper_caiso_train.log` |
| NorPool | `paper_nordpool` | 720 | 0.708 | 0.609 | `logs/paper_nordpool_train.log` |

串行队列：[`scripts/train_remaining_8.sh`](scripts/train_remaining_8.sh) · 汇总：[`result.txt`](result.txt)

### 8.2 论文协议网格搜索（Phase L + S + M）

Phase L/S 已完成（2026-07-15 11:04 — 2026-07-16 18:14，117 次实验，3 workers 并行）。
Phase M 多变量已完成（2026-07-17，9 次实验，4 workers，物理 GPU 4/5/6/7）。

| 阶段 | 状态 | 次数 |
|------|------|------|
| Phase L（lookback L∈{96,192,336,720,1440}） | ✅ 完成 | 45/45 |
| Phase S（8 种 smoothed_factors） | ✅ 完成 | 72/72 |
| Phase M（多变量 Table 2） | ✅ 完成 | 9/9 |

**网格搜索最优单变量结果**（Phase S，详见 [`results/grid_summary.md`](results/grid_summary.md)）：

| 数据集 | 最优 L | 最优 smoothed_factors | 网格 MAE | 网格 MSE | 论文 MAE | MAE Gap | 基线 MAE |
|--------|--------|----------------------|----------|----------|----------|---------|----------|
| Exchange | 96 | 51 201 | 0.102 | 0.019 | 0.094 | +8.3% | 0.110 |
| ETTh1 | 720 | 5 25 51 201 | 0.230 | 0.089 | 0.196 | +17.4% | 0.225 |
| ETTm1 | 1440 | 25 51 201 | 0.163 | 0.049 | 0.149 | +9.1% | 0.173 |
| Electricity | 720 | 25 51 | 0.388 | 0.293 | 0.332 | +17.0% | 0.411 |
| Traffic | 1440 | 51 201 | **0.203** | 0.123 | 0.197 | +3.0% | 0.249 |
| Wind | 720 | 5 25 51 201 | 1.290 | 2.780 | 1.168 | +10.5% | 1.293 |
| Weather | 720 | 25 51 201 | 0.105 | 0.022 | 0.032 | +227.9% | 0.114 |
| Caiso | 720 | 25 51 201 | 0.227 | 0.148 | 0.212 | +7.1% | 0.253 |
| NorPool | 1440 | 25 51 201 | 0.710 | 0.885 | 0.609 | +16.6% | 0.708 |

要点：ETTm1/ECL 最优 L 与论文 Table 8 一致（1440/720）；Traffic 网格后接近论文；Weather 仍差距大。

全量记录：[`results/grid_search.csv`](results/grid_search.csv) · 日志：`logs/grid/{L,S,M}/`

**Phase M 多变量结果**（Table 2，使用 Phase S 最优 L/S；截至 2026-07-18）：

| 数据集 | L | smoothed_factors | MAE | MSE | 论文 MAE | MAE Gap | 状态 | 日志 |
|--------|---|------------------|-----|-----|----------|---------|------|------|
| Exchange | 96 | 51 201 | 0.094012 | 0.020483 | 0.082 | +14.6% | ✅ 完成 | `logs/grid/M/Exchange_L96_ftM.log` |
| ETTh1 | 720 | 5 25 51 201 | 0.488847 | 0.532789 | 0.422 | +15.8% | ✅ 完成 | `logs/grid/M/ETTh1_L720_ftM.log` |
| ETTm1 | 1440 | 25 51 201 | 0.426221 | 0.424432 | 0.373 | +14.3% | ✅ 完成 | `logs/grid/M/ETTm1_L1440_ftM.log` |
| Electricity | 720 | 25 51 | 0.280152 | 0.181479 | 0.252 | +11.2% | ✅ 完成 | `logs/grid/M/Electricity_L720_ftM.log` |
| Traffic | 1440 | 51 201 | 0.382662 | 0.563476 | 0.320 | +19.6% | ✅ 完成 | `logs/grid/M/Traffic_L1440_ftM.log` |
| Wind | 720 | 5 25 51 201 | 0.749702 | 1.158288 | 0.675 | +11.1% | ✅ 完成 | `logs/grid/M/Wind_L720_ftM.log` |
| Weather | 720 | 25 51 201 | 0.698037 | 13.531045 | 0.324 | +115.4% | ✅ 完成 | `logs/grid/M/Weather_L720_ftM.log` |
| Caiso | 720 | 25 51 201 | 0.436162 | 4.136971 | 0.219 | +99.2% | ✅ 完成 | `logs/grid/M/Caiso_L720_ftM.log` |
| NorPool | 1440 | 25 51 201 | 0.655940 | 0.748502 | 0.604 | +8.6% | ✅ 完成 | `logs/grid/M/NorPool_L1440_ftM.log` |

主日志：`logs/grid_phase_m_multi_gpu.log`

### 8.3 ASR/ASG 研究分支（2026-07-19 至 2026-07-21）

当前已完成 ASR/ASG 系列实验，并完成最终 9 数据集 Residual Safe-ASG 对比。所有新增功能均通过显式开关启用，原 mr-Diff 默认训练路径保持兼容。

| 版本 | 核心改动 | 实验范围 | 结论 | 结果 |
|------|----------|----------|------|------|
| ASR-Diff v1 | spectral component target + 多 stage guidance | 9 数据集单变量 K=1/2/3 | K=1 最稳，K=2/3 多数退化 | `results/asr_univariate.csv`, `results/asr_summary.md` |
| ASR-Diff v2 | residual refinement：base 预测完整 Y，refine 预测 `Y-prev_hat` | 9 数据集单变量 `num_refine=0/1/2` | ETTh1 K=3 和 Weather K=2 有收益，但多阶段仍不普遍稳定 | [`results/asr_v2_summary.md`](results/asr_v2_summary.md) |
| ASR-Diff v3 | 对 refinement target 做 residual spectrum selection | ETTh1 gating：ratio=0.5/0.8/0.9，K=1/2/3 | 未超过 v2，K=2/3 退化，因此未跑 9 数据集 | [`results/asr_v3_summary.md`](results/asr_v3_summary.md) |
| ASG-Diff v4 | 只升级 spectral guidance：FFT amplitude/energy → learnable spectral gate → condition | 9 数据集单变量，mr-Diff vs FFT guidance vs ASG guidance | ASG 在 4/9 上优于 FFT，在 6/9 上优于本次 mr-Diff；Weather/Caiso 明确负结果 | [`results/asg_v4_summary.md`](results/asg_v4_summary.md) |
| ASG-Diff v5/v6 | spectral reweight / normalized_reweight | ETTh1/ETTm1/Weather/Caiso sanity | normalized_reweight 对 Weather 最强，但不适合作为统一最终方法 | [`results/asg_v5_summary.md`](results/asg_v5_summary.md), [`results/asg_v6_summary.md`](results/asg_v6_summary.md) |
| Safe-ASG / Learnable Safe-ASG | 固定/可学习安全门控 | 4 数据集 sanity 与 fixed grid | fixed Safe 可在部分数据集达较好 oracle，但 validation 选择不稳定 | [`results/fixed_safe_asg_grid_summary.md`](results/fixed_safe_asg_grid_summary.md), [`results/learnable_safe_asg_summary.md`](results/learnable_safe_asg_summary.md) |
| Residual Safe-ASG | 以 FFT guidance 为 anchor，Safe-ASG 作为 residual correction | 4 数据集 sanity + 最终 9 数据集固定配置 | 最终固定配置 9/9 完成；MAE 对 mr-Diff 赢 6/9，对 FFT 赢 5/9 | [`results/final_9datasets_summary.md`](results/final_9datasets_summary.md) |

#### ASR-Diff v2 单变量结果

`R = --num_refine`，总 diffusion workers/stages 为 `K = R + 1`。

| Dataset | Best K | v2 MAE | v2 MSE | Grid MAE | Paper MAE | 备注 |
|---------|--------|--------|--------|----------|-----------|------|
| Exchange | 2 | 0.1034 | 0.0197 | 0.1018 | 0.094 | 小幅弱于 grid |
| ETTh1 | 3 | 0.2110 | 0.0751 | 0.2301 | 0.196 | v2 最重要正结果 |
| ETTm1 | 1 | 0.1628 | 0.0484 | 0.1626 | 0.149 | 基本持平 |
| Electricity | 1 | 0.3491 | 0.2810 | 0.3883 | 0.332 | 明显优于 grid |
| Traffic | 1 | 0.2053 | 0.1225 | 0.2028 | 0.197 | 略弱于 grid |
| Wind | 1 | 1.2688 | 2.5857 | 1.2905 | 1.168 | 优于 grid |
| Weather | 2 | 0.0624 | 0.0074 | 0.1049 | 0.032 | 显著优于 grid，但仍远弱于论文 |
| Caiso | 1 | 0.2244 | 0.1416 | 0.2271 | 0.212 | 小幅优于 grid |
| NorPool | 1 | 0.6903 | 0.8516 | 0.7104 | 0.609 | 小幅优于 grid |

#### ASG-Diff v4 三方对比

v4 使用每个数据集的 v2-best `num_refine`，并关闭 v3 residual target filtering。`mrdiff` 是本轮 runner 复跑的原 mr-Diff；`fft` 是 v2 旧 spectral guidance；`asg` 是新 Adaptive Spectral Gate。

| Dataset | FFT/ASG K | mr-Diff MAE | FFT MAE | ASG MAE | ASG vs FFT |
|---------|-----------|-------------|---------|---------|------------|
| Exchange | 2 | 0.1026 | 0.1034 | 0.1099 | +6.3% |
| ETTh1 | 3 | 0.2332 | 0.2110 | 0.2098 | -0.6% |
| ETTm1 | 1 | 0.1625 | 0.1628 | 0.1590 | -2.3% |
| Electricity | 1 | 0.3807 | 0.3491 | 0.3541 | +1.4% |
| Traffic | 1 | 0.2023 | 0.2053 | 0.2007 | -2.2% |
| Wind | 1 | 1.3549 | 1.2688 | 1.2490 | -1.6% |
| Weather | 2 | 0.0622 | 0.0624 | 0.0957 | +53.3% |
| Caiso | 1 | 0.2249 | 0.2244 | 0.3045 | +35.7% |
| NorPool | 1 | 0.7123 | 0.6903 | 0.6981 | +1.1% |

要点：

- ASG 相比 FFT guidance 在 ETTh1、ETTm1、Traffic、Wind 上改善 MAE。
- ASG 相比本轮 mr-Diff 在 ETTh1、ETTm1、Electricity、Traffic、Wind、NorPool 上改善 MAE。
- ASG 对 Weather/Caiso 明显有害，后续优先分析 gate weights 是否压制了关键低频/季节频段。
- 论文 MAE 目标仍未被任何 ASR/ASG 单变量版本超过。

#### 最终 9 数据集 Residual Safe-ASG

最终主配置固定为：

```text
alpha=0.25, rho=0.25, residual_lambda=0.10
c = c_base + residual_lambda * (c_safe - c_base)
```

主表使用固定 Residual Safe-ASG 结果；已有 sanity 行按 validation-MSE-selected test metrics 复用，不使用 oracle test-best 配置。详见 [`results/final_9datasets_summary.md`](results/final_9datasets_summary.md) 和 [`results/final_9datasets_main.csv`](results/final_9datasets_main.csv)。

| Dataset | mr-Diff MAE | FFT MAE | Residual Safe-ASG MAE | vs mr-Diff | vs FFT |
|---------|-------------|---------|------------------------|------------|--------|
| Exchange | 0.1026 | 0.1034 | 0.1098 | +7.0% | +6.2% |
| ETTh1 | 0.2332 | 0.2110 | 0.2117 | -9.2% | +0.3% |
| ETTm1 | 0.1625 | 0.1628 | 0.1613 | -0.7% | -0.9% |
| Electricity | 0.3807 | 0.3491 | 0.3464 | -9.0% | -0.8% |
| Traffic | 0.2023 | 0.2053 | 0.2042 | +0.9% | -0.5% |
| Wind | 1.3549 | 1.2688 | 1.2723 | -6.1% | +0.3% |
| Weather | 0.0622 | 0.0624 | 0.0566 | -9.0% | -9.3% |
| Caiso | 0.2249 | 0.2244 | 0.2252 | +0.1% | +0.4% |
| NorPool | 0.7123 | 0.6903 | 0.6901 | -3.1% | -0.0% |

| Dataset | mr-Diff MSE | FFT MSE | Residual Safe-ASG MSE | vs mr-Diff | vs FFT |
|---------|-------------|---------|------------------------|------------|--------|
| Exchange | 0.0190 | 0.0197 | 0.0223 | +17.5% | +13.5% |
| ETTh1 | 0.0904 | 0.0751 | 0.0747 | -17.5% | -0.6% |
| ETTm1 | 0.0487 | 0.0484 | 0.0475 | -2.5% | -1.8% |
| Electricity | 0.3033 | 0.2810 | 0.2906 | -4.2% | +3.4% |
| Traffic | 0.1239 | 0.1225 | 0.1237 | -0.2% | +0.9% |
| Wind | 2.8709 | 2.5857 | 2.5819 | -10.1% | -0.1% |
| Weather | 0.0338 | 0.0074 | 0.0079 | -76.5% | +7.6% |
| Caiso | 0.1497 | 0.1416 | 0.1428 | -4.6% | +0.9% |
| NorPool | 0.8918 | 0.8516 | 0.8544 | -4.2% | +0.3% |

计数：

- Residual Safe-ASG 固定配置完成：9/9
- Residual Safe-ASG MAE 优于 mr-Diff：6/9
- Residual Safe-ASG MAE 优于 FFT guidance：5/9

#### ASR/ASG 新参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--use_asr` | `False` | 启用 ASR/ASG guidance/refinement 路径 |
| `--num_refine` | `None` | residual refinement 次数；`K=num_refine+1` |
| `--num_stages` | `3` | legacy 参数；启用 ASR 且未传 `num_refine` 时按 `num_stages-1` 推导 |
| `--use_asr_v3` | `False` | 启用 v3 frequency-filtered residual target；v4 实验必须保持 `False` |
| `--residual_energy_ratio` | `0.8` | v3 保留 residual 频域累计能量比例 |
| `--use_asg` | `False` | 启用 v4 Adaptive Spectral Gate guidance |
| `--lambda_gate` | `0.001` | ASG gate regularization 权重 |
| `--save_test_artifacts` | `True` | 是否保存 `pred.npy/true.npy/png`；大规模 runner 建议设为 `False` |

#### ASR/ASG 脚本

```bash
# ASR-Diff v2：9 数据集单变量，K=1/2/3
python -u scripts/run_asr_v2_univariate.py --workers 4 --gpus 2,3,4,5

# ASR-Diff v3：ETTh1 或指定数据集 ratio ablation
python -u scripts/run_asr_v3_univariate.py --dataset ETTh1 --workers 4 --gpus 2,3,4,5

# ASG-Diff v4：mr-Diff vs FFT guidance vs ASG guidance
python -u scripts/run_asg_v4_univariate.py --mode all --workers 3 --gpus 2,3,5

# 最终 9 数据集：mr-Diff / FFT guidance / Residual Safe-ASG 主表
python -u scripts/run_final_9datasets.py --workers 3 --gpus 2,3,5
python scripts/summarize_final_9datasets.py
```

ASG 测试会保存平均 gate weights：

```
checkpoints/<setting>/spectral_gate_weights.csv
```

字段为 `frequency_index, average_weight`，用于论文图。

---

## 9. 训练流程说明

```
iclr24_main_default.py
  └─ Exp_Main(args)
       ├─ _get_data()      # 按 --dataset 选 dataloader
       ├─ train()          # Adam + early stopping → checkpoints/<setting>/checkpoint.pth
       └─ test()           # 加载 best checkpoint，输出 MAE/MSE 等到 result.txt
```

- `setting` 命名格式：`DDPM_<data>_ftS_sl336_ll336_pl168_lr0.001_bs64_invFalse_itr0_<tag>`
- 仅测试已有模型：加 `--evaluate True`，且 `setting` 需与训练时一致

---

## 10. 网格搜索（论文协议）

按论文 Appendix：先搜 lookback **L**，再搜 stages **S**；可选 Phase M 多变量（Table 2）。

### 脚本与配置

| 文件 | 用途 |
|------|------|
| [`scripts/experiment_grid.yaml`](scripts/experiment_grid.yaml) | 9 数据集 pred_len、batch_size、L/S 候选、论文 MAE 目标 |
| [`scripts/run_grid_search.py`](scripts/run_grid_search.py) | 编排器：断点续跑、OOM 重试、CSV 记录 |
| [`scripts/run_grid_search.sh`](scripts/run_grid_search.sh) | L→S→M 全流程（`--phase all`） |
| [`scripts/run_grid_search_phase_s.sh`](scripts/run_grid_search_phase_s.sh) | **仅 Phase S**（跳过 M） |
| [`scripts/summarize_grid.py`](scripts/summarize_grid.py) | 生成 `results/grid_summary.md` |

### 用法

```bash
cd /root/mrDiff/mrDiff
conda activate timediff

# 仅 Phase S（推荐：已完成 L 后直接搜 S）
WORKERS=3 bash scripts/run_grid_search_phase_s.sh

# 分阶段 / 单数据集
python scripts/run_grid_search.py --phase L --workers 3
python scripts/run_grid_search.py --phase S --workers 3
python scripts/run_grid_search.py --phase M --workers 4 --gpus 4,5,6,7   # 多变量，断点续跑

# 全流程 + pipeline（某数据集 L 完成后立即搜 S）
WORKERS=3 nohup bash scripts/run_grid_search.sh > logs/grid_master.log 2>&1 &

# 汇总结果
python scripts/summarize_grid.py
```

| 参数 | 说明 |
|------|------|
| `--workers N` | 并行训练数（默认 3，见 `experiment_grid.yaml`） |
| `--gpus 4,5,6,7` | 多 GPU 轮询调度。编排器会给每个子进程设置 `CUDA_VISIBLE_DEVICES=<物理卡>`，子进程内部使用 `--gpu 0` |
| `--pipeline` | L 完成后立即开始该数据集的 S 网格 |
| `--dataset Weather` | 仅跑指定数据集 |
| `--phase L/S/M/all` | 选择阶段 |

### 搜索空间

- **L**：`{96, 192, 336, 720, 1440}`，选优指标：验证集 Vali Loss（MSE）
- **S**（`smoothed_factors`）：8 种组合（S=2~5，见 yaml）
- **固定**：`train_epochs=200`, `lr=0.001`, `patience=10`, `label_len=seq_len`

### 结果文件

| 文件 | 内容 |
|------|------|
| `results/grid_search.csv` | 每次实验（phase/L/S/M、vali MSE、test MAE、test MSE、status） |
| `results/grid_summary.md` | 最优 L/S 与论文 Table 1/2 对比 |
| `logs/grid/{L,S,M}/` | 各实验训练日志 |

### OOM 与耗时说明

- OOM 时编排器自动将 `batch_size` 减半重试（最低 4）
- Weather（`pred_len=672`）训练 step 多、epoch 慢；Caiso/NorPool **test 集极大**（6 万+ 条），每条需完整扩散推理，单次实验 test 阶段可达 **~1 小时**
- 并行 3 workers 时 GPU 利用率可达 ~99%；显存约 12 GB/32 GB

### 用最优超参重训示例（Traffic）

```bash
python -u iclr24_main_default.py \
  --dataset autoformer_traffic --features S \
  --seq_len 1440 --label_len 1440 --pred_len 168 \
  --smoothed_factors 51 201 \
  --train_epochs 200 --batch_size 64 --gpu 0 \
  --tag grid_best_traffic
```

---

## 11. 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| `FileNotFoundError: ETTh1.csv` | 未在 `mrDiff/` 下运行，或软链丢失 | 检查 cwd 和 `../datasets/` |
| 多 GPU 下 checkpoint 加载报 `torch.cuda.device_count() is 1` | 物理 GPU id 与子进程可见 GPU id 混用 | 已修复：子进程内部统一 `cuda:0`；用 `scripts/run_grid_search.py --gpus ...` 启动 |
| `drop() got an unexpected keyword argument` | pandas 版本 | 已修复，确认用本仓库代码 |
| `AttributeError: Inf` | NumPy 2.x | 已修复 |
| 测试阶段 `ValueError: setting an array element with a sequence` | batch 不等长 | 已修复 |
| CUDA OOM | pred_len 大 / batch 大 / 并行过多 | 降 `--batch_size` 或 `WORKERS` |
| Caiso/NorPool 极慢 | test 集 4–6 万条，全量扩散推理 | 正常；或 subsample test（需改代码） |
| 日志无输出 | Python 缓冲 | 用 `python -u` 或 `PYTHONUNBUFFERED=1` |
| `OSError: [Errno 28] No space left on device` | `checkpoints/` 下保存了大量 `pred.npy/true.npy/png`，Caiso/NorPool 预测数组尤其大 | 删除可再生测试产物；大规模实验加 `--save_test_artifacts False` |

---

## 12. 相关文件

| 文件 | 用途 |
|------|------|
| `data/README.md` | 数据集下载与路径说明 |
| `requirements.txt` | Python 依赖（含 `pyyaml`） |
| `result.txt` | 基线训练测试指标汇总 |
| `results/grid_search.csv` | 网格搜索全量记录（Phase L/S 117 次；Phase M 9 次；共 126 次实验） |
| `results/grid_summary.md` | 网格搜索最优超参、本地 MAE/MSE vs 论文 MAE |
| `results/asr_summary.md` | ASR-Diff v1 单变量 K=1/2/3 汇总 |
| `results/asr_v2_summary.md` | ASR-Diff v2 residual refinement 汇总 |
| `results/asr_v3_summary.md` | ASR-Diff v3 ETTh1 gating 实验汇总 |
| `results/asg_v4_summary.md` | ASG-Diff v4 三方对比汇总 |
| `results/asg_v5_summary.md` | ASG-Diff v5 reweight sanity 汇总 |
| `results/asg_v6_summary.md` | ASG-Diff v6 normalized_reweight sanity 汇总 |
| `results/fixed_safe_asg_grid_summary.md` | fixed Safe-ASG grid 汇总 |
| `results/residual_safe_asg_summary.md` | Residual Safe-ASG sanity 汇总 |
| `results/final_9datasets_main.csv` | 最终 9 数据集 mr-Diff / FFT guidance / Residual Safe-ASG 主结果 |
| `results/final_9datasets_summary.md` | 最终 9 数据集主表与已有 ablation 汇总 |
| `logs/`、`logs/grid/` | 训练与网格搜索日志 |
| `checkpoints/` | 模型权重与预测可视化 |
| `scripts/` | 训练队列与网格搜索脚本 |

---

## 13. 给后续 agent 的任务清单

**已完成**：9 数据集基线训练 + Phase L/S 网格搜索 + Phase M 9/9 + ASR-Diff v1/v2/v3 + ASG-Diff v4/v5/v6 + Safe-ASG/Learnable Safe-ASG/Residual Safe-ASG sanity + 最终 9 数据集 Residual Safe-ASG 主实验。最新复现实验见 [`results/grid_summary.md`](results/grid_summary.md)，最新研究分支见 [`results/final_9datasets_summary.md`](results/final_9datasets_summary.md)。

**服务器关停/重启后的检查步骤**：

1. 进入仓库并激活环境：

   ```bash
   cd /root/mrDiff/mrDiff
   source /root/miniconda3/etc/profile.d/conda.sh
   conda activate timediff
   ```

2. 检查软链：

   ```bash
   ls ../datasets/SCINet_timeseries/ETT-data/ETT/ETTh1.csv
   ls ../datasets/prediction/data_autoformer/traffic/traffic.csv
   ```

3. 生成或刷新汇总：

   ```bash
   python scripts/summarize_grid.py
   python scripts/summarize_final_9datasets.py
   ```

后续可选：

1. **Residual Safe-ASG 负/弱结果排查**：Exchange、Traffic、Caiso 相比 mr-Diff 或 FFT 没有改善；读取 `spectral_gate_weights.csv`，检查 residual correction 是否压制关键频率。
2. **Weather 专项排查**：最终 Residual Safe-ASG MAE 0.0566，仍明显高于论文 0.032；查 normalization / 目标列 / inverse / dataloader 切分。
3. **Caiso 多变量专项排查**：MAE 0.436 vs 论文 0.219，MSE 4.137 明显偏高，优先查多变量 dataloader、目标列和反归一化。
4. **Residual Safe-ASG 超参消融**：固定主表使用 `rho=0.25, residual_lambda=0.10`；Weather sanity 中 `rho=1.0, residual_lambda=0.50` 更好，可单独验证是否适合 per-dataset selection。
5. **最优超参正式复现**：用第 8.2 节 L+S 重训 + `--itr 5` 报告 mean±std（论文 Table 7）。
6. **仅测试已有 checkpoint**：`--evaluate True`，`setting` 需与训练 tag 一致。

---

## 14. 2026-07-21 当前实验状态（给下一个对话）

本节记录最近一轮连续实验的完整上下文。后续 agent 请先读本节，再读相关方案文件和结果文件。

### 14.1 已实现的主要代码改动

核心文件：

| 文件 | 当前作用 |
|------|----------|
| `exp/exp_main.py` | validation 同时计算 MSE/MAE；训练保存两个 checkpoint：`checkpoint.pth` 为 validation-MSE 最优，`checkpoint_vali_mae.pth` 为 validation-MAE 最优；`test()` 支持 `--test_checkpoint`，非默认 checkpoint 的 metrics 会保存为带 checkpoint stem 的文件 |
| `iclr24_main_default.py` | 新增 `--evaluate_vali`、`--test_checkpoint`、`--asg_mode residual_safe`、`--residual_lambda` |
| `models_diffusion/spectral_guidance.py` | 支持 ASG modes：`gate`、`reweight`、`normalized_reweight`、`safe`、`learnable_safe`、`residual_safe`；`reweight/normalized_reweight/safe/learnable_safe/residual_safe` 的 `gate_loss()` 返回 `None` |
| `models_diffusion/DDPM.py` | 新增 anchored Residual Safe-ASG 分支：旧 FFT guidance 作为 anchor，Safe-ASG 作为 correction |

Residual Safe-ASG 精确公式：

```text
c_base = AdaptiveSpectralDecomposer(x_past)[0] -> SpectralGuidanceEncoder
c_safe = Safe-ASG amplitude path
c = c_base + residual_lambda * (c_safe - c_base)
```

注意：这是确认后的 Option 2。`residual_lambda=0` 严格等价当前已有 FFT guidance baseline；因此 Residual Safe-ASG 使用两个分支/两个 encoder，不采用“共享 encoder”的早期想法。

新增脚本：

| 文件 | 用途 |
|------|------|
| `scripts/run_fixed_safe_asg_grid.py` | 跑 fixed Safe-ASG grid，保存 MSE-selected 与 MAE-selected 两套 test 指标 |
| `scripts/revalidate_fixed_safe_asg_grid.py` | 对复用旧 checkpoint 回填 validation MSE/MAE |
| `scripts/summarize_fixed_safe_asg_grid.py` | fixed Safe-ASG grid 汇总 |
| `scripts/run_residual_safe_asg_univariate.py` | 跑 Residual Safe-ASG 4 数据集 sanity grid |
| `scripts/summarize_residual_safe_asg.py` | Residual Safe-ASG 汇总，对比 FFT/v5/v6/fixed Safe/Learnable |
| `scripts/run_final_9datasets.py` | 跑最终 9 数据集 Residual Safe-ASG，并复用已有 mr-Diff / FFT baseline |
| `scripts/summarize_final_9datasets.py` | 生成最终 9 数据集主表与已有 ablation 汇总 |

### 14.2 已完成实验和结果文件

ASR/ASG 研究分支已累计完成：

| 结果文件 | 状态 |
|----------|------|
| `results/asr_v2_univariate.csv`, `results/asr_v2_summary.md` | 9 数据集 ASR-Diff v2 residual refinement 完成 |
| `results/asg_v4_univariate.csv`, `results/asg_v4_summary.md` | 9 数据集 mr-Diff / FFT / ASG gate 三方对比完成 |
| `results/asg_v5_univariate.csv`, `results/asg_v5_summary.md` | ETTh1/ETTm1/Weather/Caiso reweight 完成 |
| `results/asg_v6_univariate.csv`, `results/asg_v6_summary.md` | ETTh1/ETTm1/Weather/Caiso normalized_reweight 完成 |
| `results/safe_asg_univariate.csv`, `results/safe_asg_summary.md` | fixed Safe-ASG sanity 完成 |
| `results/learnable_safe_asg_univariate.csv`, `results/learnable_safe_asg_summary.md` | Learnable Safe-ASG sanity 完成 |
| `results/fixed_safe_asg_grid.csv` | fixed Safe-ASG 4 数据集 full grid，48 行完整 |
| `results/fixed_safe_asg_grid_revalidated.csv` | fixed grid 复用 checkpoint validation 回填完成，48 行完整 |
| `results/fixed_safe_asg_grid_summary.md` | fixed grid 汇总完成 |
| `results/residual_safe_asg_univariate.csv` | Residual Safe-ASG 4 数据集 sanity grid，36/36 success |
| `results/residual_safe_asg_summary.md` | Residual Safe-ASG 汇总完成 |
| `results/final_9datasets_main.csv` | 最终 9 数据集主结果完成，27/27 行 success |
| `results/final_9datasets_summary.md` | 最终 9 数据集主表和已有 ablation 汇总完成 |

Residual Safe-ASG sanity grid 运行矩阵：

```text
datasets = ETTh1, ETTm1, Weather, Caiso
alpha = 0.25
rho in {0.25, 0.5, 1.0}
residual_lambda in {0.1, 0.25, 0.5}
total = 4 * 3 * 3 = 36
```

Residual Safe-ASG sanity 核心 MAE：

| Selection | ETTh1 | ETTm1 | Weather | Caiso |
|-----------|------:|------:|--------:|------:|
| validation-MSE selected | 0.2171 | 0.1612 | 0.0484 | 0.2251 |
| validation-MAE selected | 0.2112 | 0.1619 | 0.0484 | 0.2250 |
| oracle test-MAE selected | 0.2112 | 0.1609 | 0.0484 | 0.2250 |

Best/important Residual Safe-ASG configs from sanity grid:

| Dataset | Useful config | MAE note |
|---------|---------------|----------|
| ETTh1 | `rho=0.25, residual_lambda=0.10` | 0.2112，接近 FFT 0.2110，避免 fixed Safe validation 选择崩到 0.25x |
| ETTm1 | `rho=1.0, residual_lambda=0.10` oracle best；`rho=0.25, lambda=0.10` fixed-final config | 约 0.1609/0.1613，略优于 FFT 0.1628，但不如 fixed Safe oracle 0.1550 |
| Weather | `rho=1.0, residual_lambda=0.50` | 0.0484，优于 FFT 0.0624，但不如 v6/fixed Safe 0.0442 |
| Caiso | `rho=0.25, residual_lambda=0.25` oracle best；`rho=0.25, lambda=0.10` fixed-final config | 约 0.2250/0.2252，接近 FFT 0.2244，明显稳于 fixed Safe validation 选择 |

### 14.3 final_exp.md 已完成方案

用户给出的最终 9 数据集方案见 `final_exp.md`，已按统一固定配置完成。

最终方法固定为 Residual Safe-ASG：

```text
alpha = 0.25
rho = 0.25
residual_lambda = 0.10
c = c_base + residual_lambda * (c_safe - c_base)
```

9 个数据集：

```text
Exchange, ETTh1, ETTm1, Electricity, Traffic, Wind, Weather, Caiso, NorPool
```

要汇总/比较的三种主方法：

```text
1. mr-Diff
2. FFT guidance
3. Residual Safe-ASG
```

重要口径：

- `mr-Diff` 和 `FFT guidance` 从 `results/asg_v4_univariate.csv` 复用。
- Residual Safe-ASG 固定配置 `alpha=0.25, rho=0.25, residual_lambda=0.10` 已覆盖 9/9。
- ETTh1、ETTm1、Weather、Caiso 复用 sanity 中相同固定配置；Exchange、Electricity、Traffic、Wind、NorPool 由 final runner 新跑。
- 主结果文件为 `results/final_9datasets_main.csv`，汇总为 `results/final_9datasets_summary.md`。

### 14.4 final_exp.md 中已发现的接口差异

`final_exp.md` 的命令模板写了：

```text
--data <DATASET_NAME>
--des final_residual_safe_asg
```

但当前代码实际入口是：

```text
--dataset <DATASET_ARG>
--tag final_residual_safe_asg
```

最终 runner 已使用以下命令模板：

```bash
python -u iclr24_main_default.py \
  --dataset <DATASET_ARG> \
  --features S \
  --seq_len <SEQ_LEN> \
  --label_len <SEQ_LEN> \
  --pred_len <PRED_LEN> \
  --smoothed_factors <FACTORS...> \
  --use_asr True \
  --num_refine <DATASET_REFINE> \
  --use_asr_v3 False \
  --use_asg True \
  --asg_mode residual_safe \
  --spectral_alpha 0.25 \
  --spectral_rho 0.25 \
  --residual_lambda 0.10 \
  --lambda_gate 0.001 \
  --train_epochs 200 \
  --batch_size <BATCH_SIZE> \
  --test_batch_size 32 \
  --learning_rate 0.001 \
  --patience 10 \
  --gpu 0 \
  --save_test_artifacts False \
  --tag final_residual_safe_asg_<DATASET>
```

已新增脚本：

```text
scripts/run_final_9datasets.py
scripts/summarize_final_9datasets.py
```

输出：

```text
results/final_9datasets_main.csv
logs/final_9datasets/
results/final_9datasets_summary.md
```

### 14.5 9 数据集最终实验配置

这些配置来自 `scripts/run_asg_v4_univariate.py` / `scripts/run_asr_v2_univariate.py`，也是 final_exp 要求的“same seq_len / label_len / pred_len / batch_size / K / num_refine settings as previous best FFT-guidance experiments”：

| Dataset | `--dataset` | seq_len/label_len | pred_len | batch_size | smoothed_factors | num_refine |
|---------|-------------|------------------:|---------:|-----------:|------------------|-----------:|
| Exchange | `autoformer_exchange` | 96 | 14 | 64 | `51 201` | 1 |
| ETTh1 | `ETTh1` | 720 | 168 | 64 | `5 25 51 201` | 2 |
| ETTm1 | `ETTm1` | 1440 | 192 | 64 | `25 51 201` | 0 |
| Electricity | `autoformer_ECL` | 720 | 168 | 64 | `25 51` | 0 |
| Traffic | `autoformer_traffic` | 1440 | 168 | 64 | `51 201` | 0 |
| Wind | `autoformer_wind` | 720 | 192 | 64 | `5 25 51 201` | 0 |
| Weather | `autoformer_weather` | 720 | 672 | 32 | `25 51 201` | 1 |
| Caiso | `caiso` | 720 | 720 | 32 | `25 51 201` | 0 |
| NorPool | `production` | 1440 | 720 | 32 | `25 51 201` | 0 |

### 14.6 最终结论

固定 Residual Safe-ASG 主实验完成：9/9 数据集成功，MAE 相比 mr-Diff 赢 6/9，相比 FFT guidance 赢 5/9。整体上它比直接 ASG gate 稳定，避免了 Weather/Caiso 在 v4 中的大幅退化；但 Exchange、Traffic、Caiso 对主配置不敏感或略退化，Weather 仍未接近论文 MAE。
