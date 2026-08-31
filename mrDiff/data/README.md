# mr-Diff 九个数据集

对应论文 *Multi-Resolution Diffusion Models for Time Series Forecasting* (ICLR 2024) Appendix B。

**状态：9/9 已全部就绪**（2026-07-14）

| 数据集 | 路径 | 维度 × 长度 | 来源 |
|--------|------|-------------|------|
| Electricity | `electricity/electricity.csv` | 321 × 26304 | HuggingFace `thuml/Time-Series-Library` |
| Traffic | `traffic/traffic.csv` | 862 × 17544 | 同上 |
| Weather | `weather/weather.csv` | 21 × 52696 | 同上 |
| Exchange | `exchange_rate/exchange_rate.csv` | 8 × 7588 | 同上 |
| ETTh1 | `ETT-small/ETTh1.csv` | 7 × 17420 | 同上 |
| ETTm1 | `ETT-small/ETTm1.csv` | 7 × 69680 | 同上 |
| Wind | `wind/wind.csv` | 7 × 48673 | PaddleSpatial（`target`→`wind_power`） |
| Caiso | `caiso/caiso_20130101_20210630.csv` | 10 × 74472 | DEPTS 数据包 |
| NorPool | `nordpool/production.csv` | 18 × 70128 | DEPTS 数据包 |

## 与训练代码的参数对应

| 论文名 | `--dataset` |
|--------|-------------|
| Electricity | `autoformer_ECL` |
| Traffic | `autoformer_traffic` |
| Weather | `autoformer_weather` |
| Exchange | `autoformer_exchange` |
| Wind | `autoformer_wind` |
| ETTh1 | `ETTh1` |
| ETTm1 | `ETTm1` |
| Caiso | `caiso` / `caiso_m` |
| NorPool | `production` / `production_m` |

训练说明见仓库根目录 `README.md`。
