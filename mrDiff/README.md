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

## 8. 当前进度（截至 2026-07-17）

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

---

## 12. 相关文件

| 文件 | 用途 |
|------|------|
| `data/README.md` | 数据集下载与路径说明 |
| `requirements.txt` | Python 依赖（含 `pyyaml`） |
| `result.txt` | 基线训练测试指标汇总 |
| `results/grid_search.csv` | 网格搜索全量记录（Phase L/S 117 次；Phase M 9 次；共 126 次实验） |
| `results/grid_summary.md` | 网格搜索最优超参、本地 MAE/MSE vs 论文 MAE |
| `logs/`、`logs/grid/` | 训练与网格搜索日志 |
| `checkpoints/` | 模型权重与预测可视化 |
| `scripts/` | 训练队列与网格搜索脚本 |

---

## 13. 给后续 agent 的任务清单

**已完成**：9 数据集基线训练 + Phase L/S 网格搜索 + Phase M 9/9；最新汇总见 [`results/grid_summary.md`](results/grid_summary.md)。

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
   ```

后续可选：

1. **Weather 专项排查**：单变量 MAE 0.105 vs 论文 0.032，多变量 MAE 0.698 vs 论文 0.324，查 normalization / 目标列 / inverse
2. **Caiso 多变量专项排查**：MAE 0.436 vs 论文 0.219，MSE 4.137 明显偏高，优先查多变量 dataloader、目标列和反归一化
3. **最优超参正式复现**：用第 8.2 节 L+S 重训 + `--itr 5` 报告 mean±std（论文 Table 7）
4. **仅测试已有 checkpoint**：`--evaluate True`，`setting` 需与训练 tag 一致
5. 读 [`results/grid_summary.md`](results/grid_summary.md) 获取各数据集最优配置和 MAE/MSE
