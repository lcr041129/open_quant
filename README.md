# open_quant — 量化基础框架

[![CI](https://github.com/lcr041129/open_quant/actions/workflows/ci.yml/badge.svg)](https://github.com/lcr041129/open_quant/actions/workflows/ci.yml)

> 在 [ShenzhenLime/open_quant](https://github.com/ShenzhenLime/open_quant) 的基础上，**重写了因子评估与回测层**，
> 跑通「数据体检 → 因子检验 → 可交易回测 → 对冲成本」的完整链路。
> 研究报告：[docs/FACTOR_REPORT.md](docs/FACTOR_REPORT.md)

---

## 结果速览

**A 股 2016-08 ~ 2026-10 ｜ 123 个月 ｜ 452,672 个股票-月 ｜ 4,938 只股票 ｜ DuckDB 1.4 GB**

| | |
|---|---|
| **因子** | **特质波动率（IVOL）** —— 20 日四因子残差标准差，取负 |
| **月度 Rank IC** | **0.0989（t = 7.76）** |
| **是不是市值影子** | **不是**：市值只解释 0.9% 截面方差；市值中性化后 IC 几乎不变 |
| **是不是彩票偏好（MAX）影子** | **不是**：对 MAX 正交化后仍保留 **54.1%** 预测力（残差 IC 0.0535，t = 7.50） |
| **分域** | 中小盘更强（组 2 IC 0.128）；大盘减半（0.062） |
| **成本（面板口径）** | 多空毛 18.45%/年 → 扣 30bps 净 15.77%/年；多头端 8.61%，相对全市场等权 **+3.76%** |
| **可交易回测（事件驱动，250 万）** | 年化 **6.70%**、夏普 **0.37**、月换手 **26.6%**、超额 **+1.44%**（vs 全市场等权 5.27%） |
| **策略容量** | 250 / 500 / 1000 / 2000 万 → 年化 **6.70 / 7.80 / 8.39 / 8.75%** |
| **对冲成本（IC 股指期货，2018–2026）** | 平均年化贴水 **10.42%**（区间 −2% ~ −18%）；**β 对冲后年化 3.63%、夏普 0.29（t = 0.85）** → **现阶段 α 撑不起中性产品** |

## 我在这套框架上做的拓展

| 拓展 | 内容 |
|---|---|
| **评估层重建** | 月频面板 + Rank IC；修复 4 处前视 / 口径问题（原版 101% 年化 → 修正后 18.45%） |
| **时点股票池** | 按日生成；剔北交所 / ST / 次新，避免幸存者偏差 |
| **数据体检** | 12 项检查 → 8 类缺陷（[docs/DATA_ISSUES.md](docs/DATA_ISSUES.md)） |
| **因子检验** | 三刀（市值中性化 / 分域 / 成本）+ MAX、特质偏度、峰度、换手率波动、Amihud 五个候选因子的正交化对照 |
| **事件驱动回测引擎** | 自写：整手下单、涨跌停/停牌、佣金（含最低 5 元/笔）+ 印花税（分段）+ 买卖价差、**除权除息现金补偿**、逐日净值 |
| **容量分析** | 不同初始资金下的收益 / 超额敏感性（250 万 ~ 2000 万） |
| **对冲成本（跨资产）** | IC 股指期货基差 / 年化贴水 / 换月成本；β 对冲回测（真实期货收益、含换月） |

## 四条结论

1. **因子有效**：月度 Rank IC 0.0989（t = 7.76），不是市值或彩票偏好的影子
2. **但超额很薄**：面板多头超额 +3.76%/年；进入可交易账户（250 万、含成本、整手）后剩 **+1.44%/年**，**alpha t = 1.42 不显著**
3. **成本与容量是瓶颈**：成本 1.66%/年，其中「最低 5 元/笔」佣金占 **54%**；资金做到 1000 万，年化 8.39%
4. **做成中性产品不划算**：IC 平均年化贴水 **10.42%**；β 对冲后年化 3.63%、夏普 0.29（t = 0.85）—— **α 不够厚，贴水吃掉了大头**

## 复现

```bash
pip install -e .
./.venv/bin/python research/run_all.py     # 数据体检 → 三刀 → MAX 正交化 → 事件回测，约 48 秒

# 对冲成本（需要 TS_TOKEN；首次先拉数据）
./.venv/bin/python research/hedge/fetch_hedge_data.py
./.venv/bin/python research/hedge/hedge_cost.py
./.venv/bin/python research/hedge/hedge_backtest.py
```

> 需要 `Data/data.db`（DuckDB，1.4 GB，未入库）。

---

## 附录：改动与审计（What I changed and why）

> 这个仓库 fork 自 [ShenzhenLime/open_quant](https://github.com/ShenzhenLime/open_quant)。
> **数据获取层保留原版**；**因子计算、评估与回测层是重写的**。
> 研究报告见 [docs/FACTOR_REPORT.md](docs/FACTOR_REPORT.md)。

### 原版有什么问题（审计发现的）

| # | 问题 | 后果 |
|---|---|---|
| 1 | 日度回测用「日历日 +1」推下一个周期 | **丢掉全部周一**（日度曲线只剩周二~周五） |
| 2 | 年化用 `242/实际天数` 拉伸 | 凭空放大 27% |
| 3 | 多空收益又减了一次基准 | 101% 里有 4.6% 是假的 |
| 4 | 四因子 beta 用**全样本**拟合 | 残差含未来信息（前视偏差） |
| 5 | 不扣交易成本、不剔不可成交 | 多空虚高 3–5 倍 |
| 6 | 指数成分股只有最新一期 | 幸存者偏差 |
| 7 | 删掉 \|涨跌幅\| ≥ 35% 的整行 | 高波股极端日消失 |
| 8 | beta 只算一次、永不更新 | 新旧残差口径不一致 |
| 9 | 全样本 3σ 缩尾 | 又一处未来信息 |
| 10 | 月度收益用 `pct_chg` 求和（应为复利） | 有偏 |

### 我怎么改的

| 改动 | 位置 |
|---|---|
| **滚动 252 日 beta、每 60 交易日重估**（去前视）；周期标签→整数 ID | `src/quant_infra/factor_calc.py`、`factor_analyze.py` |
| **时点股票池 universe**（剔北交所/ST/次新，按日生成） | `src/quant_infra/`、`research/data_quality/universe.py` |
| **月度面板 + Rank IC 评估**（自写） | `research/factor_analysis/monthly_data.py` |
| **任务 3「三刀」**：市值中性化 / 分域 / 成本 | `research/factor_analysis/knife1~3*.py` |
| **任务 4 MAX 正交化对照组** | `research/factor_analysis/knife4_orthogonal.py` |
| **事件驱动回测引擎**（整手、涨跌停、成本、除权除息、净值） | `research/backtest/engine.py` |
| **数据体检**（8 类缺陷 → `docs/DATA_ISSUES.md`） | `research/data_quality/` |

### 改完结论怎么变

| 口径 | 原版 | 修正后 |
|---|---|---|
| 多空年化 | **101%**（日度 95.9%） | **18.45%（毛）/ 15.77%（净 30bps）** |
| 月度 Rank IC | 0.05（`summary.csv`） | **0.0989（t = 7.76）** |
| 事件驱动回测（250 万、含成本、整手） | — | **年化 6.70%，相对全市场等权 +1.44%** |

**一条命令复现**（需要 `Data/data.db` 已存在，1.4GB，未入库）：

```bash
pip install -e .
./.venv/bin/python research/run_all.py     # 数据体检 → 三刀 → MAX → 回测，约 1 分钟
```

产出：`docs/data_health_report.md`、`research/factor_analysis/output/knife*.csv`、
`research/backtest/output/engine_nav.csv / engine_nav.png / nav_sensitivity.csv`。

---

## 📖 写在前面

> **熙熙攘攘，皆为利往，安于传道，能有几何？**
>
> 恰逢大一暑假，我看到油管上一个介绍 AI 量化交易的视频，便觉得量化很有意思。**让电脑交易，自己坐享其成，岂不美哉？** 然而初次的尝试却在各种环境配置、接口选择上接连碰壁，无奈之下，只好放弃。
>
> 一年之后，学院的《量化投资》课程给了我重操旧业的机会。在专业平台的助力下，我能花上几个周末的时间来学习研究，却未曾感到疲惫。也是在那时，通过几期视频，我便掌握了 SQL、Pandas的基础语法，也入门了机器学习。由此感慨，**量化并非深不可测，许多人只是被那些晦涩的技术名词挡在了门外。**
>
> 课程结束以后，我决定脱离云平台，尝试在本地搭建一套完整的量化环境。在这个过程中，又继续不断摸索，在数据下载、处理上掉了不少坑，最终整个环境才初具雏形。回想起这一路的不易，我便决定将搭建的这个环境在 GitHub 上免费地分享出来。我相信，这个项目能让更多想入门的朋友少走弯路，**从第一行成功返回的数据开始，感受量化的魅力** 。

---

## 为什么还需要这个仓库？

你可能会问：**现在 Tushare 有 MCP、Skill 等工具，AI Agent 都能直接下载数据了，为什么还需要这个仓库？**

确实，借助 Tushare MCP，你可以让 AI 直接获取数据。**但数据下载只是量化研究的第一步**——拿到数据后，你还需要：

- **数据存储与管理**：如何高效地存储、更新、查询海量行情数据？
- **因子计算**：如何基于原始行情计算各类定价因子？如何避免未来数据泄漏？
- **因子评估**：如何用科学的方法评估因子的 IC、IR、Sharpe？如何做分组回测？
- **交易模拟**：如何在回测中加入手续费、滑点、板块过滤，更贴近实盘？

这个仓库提供的就是**从数据到研究的完整工具链**——不只是帮你"拿到数据"，而是帮你**规范地做研究**，少踩坑、少走弯路。

---

`src/quant_infra` 是一套基于 **Tushare** 数据源、面向 A 股量化研究的基础设施库，提供从数据入库、因子预处理到因子评估、模拟交易的完整代码。所有行情数据以 **DuckDB** 本地数据库存储，避免对大 CSV 文件的反复读写；核心计算任务通过 **Joblib** 并行加速。

---

## 获取示例因子

本仓库使用 **Git Submodule** 管理因子库，克隆时请根据需要选择以下方式：

```bash
# 推荐：同时获取示例因子
git clone --recursive https://github.com/ShenzhenLime/open_quant.git

# 已克隆但尚未初始化子模块
git submodule update --init --recursive

# 不需要示例因子
git clone https://github.com/ShenzhenLime/open_quant.git
```

---

## 量化真经

- 打板策略不可信，实际交易时，根本不可能以开盘价或前一日收盘价成交。更专业的来说：**没有考虑滑点**。
- 从定价知识来看，逻辑简单的，通常没有好用的
- 在大盘股（估值低）和小盘股（业绩好）之间来回轮换的策略很多，聚宽社区里很常见，但本质上是风险的暴露

---

## 目前回测不错的因子

- spec_vol 特质波动率

---

## 模块总览

```
src/quant_infra/
├── const.py          # 全局常量
├── db_utils.py       # DuckDB 读写工具
├── get_data.py       # 行情 & 基本面数据多进程获取（Tushare）
├── factor_calc.py    # 定价因子 & 残差收益计算
├── factor_analyze.py # 因子评估 & 可视化
└── trade.py          # 真实交易模拟回测（含手续费 & 滑点）
```

---

## 模块详解

### `const.py` — 全局常量

| 常量                   | 说明                                                      |
| ---------------------- | --------------------------------------------------------- |
| `INDEX_NAME_TO_CODE` | 指数名称 → Tushare 代码映射（中证800、中证1000、全市场） |
| `FREQ_MAP`           | 中文频率 → Pandas 频率缩写（日度/周度/月度 → D/W/M）    |

---

### `db_utils.py` — 数据库工具

以 DuckDB 文件（`Data/data.db`）作为统一数据仓库，封装了三个核心函数：

| 函数                                       | 说明                                                                          |
| ------------------------------------------ | ----------------------------------------------------------------------------- |
| `init_db()`                              | 初始化并返回数据库连接，自动创建目录                                          |
| `read_sql(query)`                        | 执行任意 SQL，返回 DataFrame                                                  |
| `write_to_db(df, table_name, save_mode)` | 将 DataFrame 写入指定表，支持`replace`（覆盖）和 `append`（追加）两种模式 |

---

### `get_data.py` — 数据获取

通过 **Tushare Pro** 接口下载数据并持久化到 DuckDB。Token 从环境变量 `TS_TOKEN` 读取，**不硬编码**于代码中。

#### 增量更新机制

`get_dates_todo(table_name)` 是所有下载函数的核心调度器，会自动完成：

1. 读取本地交易日历（`Data/Metadata/trade_day.csv`），如日历过期则自动更新；
2. 查询 DuckDB 中目标表的最新日期；
3. 返回"尚未入库"的交易日列表，**避免重复下载**。

#### 数据获取函数

| 函数                           | DuckDB 表 / 本地文件             | 说明                                                                                      |
| ------------------------------ | -------------------------------- | ----------------------------------------------------------------------------------------- |
| `get_stock_data_by_date()`   | `stock_bar`                    | 全市场股票日频行情（open/close/pct_chg 等），自动过滤涨跌幅异常（>35%）数据，内置重试机制 |
| `get_daily_basic()`          | `daily_basic`                  | 每日指标（PB、PE、总市值、换手率等）                                                      |
| `get_index_data(index_code)` | `index_data`                   | 指定指数的日频行情                                                                        |
| `get_ins(index_code)`        | `Data/Metadata/{code}_ins.csv` | 获取指数最近一个月的成分股列表                                                            |
| `get_trade(start, end)`      | `Data/Metadata/trade_day.csv`  | 更新交易日历                                                                              |

所有日频数据下载均通过 `joblib.Parallel` + `tqdm` 进行**多进程并行**，并内置限流重试（遇到 Tushare 频率限制时自动等待）。

---

### `factor_calc.py` — 因子计算

#### 1. Fama-French 四因子（`compute_pricing_factors()`）

基于全市场日线数据，按交易日并行计算 MKT / SMB / HML / UMD 四个定价因子，结果写入 `pricing_factors` 表。

| 因子          | 计算逻辑                                                                             |
| ------------- | ------------------------------------------------------------------------------------ |
| **MKT** | 当日全市场股票平均收益率                                                             |
| **SMB** | 按**上月末流通市值**排序，后三分之一（小盘）减去前三分之一（大盘）的收益       |
| **HML** | 按**上月末 PB** 排序，前三分之一（低PB/价值）减去后三分之一（高PB/成长）的收益 |
| **UMD** | 按**上月累积收益率**排序，后三分之一（强势）减去前三分之一（弱势）的收益       |

> 所有排序基准均使用**上月末**已知数据，杜绝未来数据泄漏。

#### 2. 股票残差收益率（`calc_resid()`）

对每只股票用全历史数据回归四因子模型（OLS），将 Beta 系数存入 `stock_betas` 表，再计算每日实际收益与模型预测值之差，得到残差收益率（`stock_resids` 表）。残差收益率可作为剥离系统性风险后的纯 Alpha 信号。

整个流程支持**增量更新**：已有 Beta 无需重新回归，仅补齐缺失日期的残差。

#### 3. 去极值（`winsorize(series, n=3)`）

按 n 倍标准差对序列上下缩尾，用于压制异常值对因子分析的干扰。

---

### `factor_analyze.py` — 因子评估

#### `evaluate_factor(factor_table, fac_freq)`

因子评估主函数，对因子在**多样本 × 多调仓频率**的所有组合下进行并行回测，输出评价指标。

**样本范围**：中证800 / 中证1000 / 全市场
**调仓频率**：根据因子自身频率自动过滤（如月频因子不会评估日度调仓）

每种组合的评估流程：

1. 若非日频，将日度收益和因子值按周期聚合；
2. 合并因子与下期收益，计算 **Rank IC**（Spearman 相关系数）；
3. 按当期因子值分 **10 组**，追踪各组日度持仓收益；
4. 输出 **IC / IR / Sharpe**（多空组合年化）及各分组累计收益。

汇总指标保存至 `factor_mining/{factor_table}/output/summary.csv`，日度多空收益序列写入 DuckDB 的 `{factor_table}_daily_ls` 表。

#### `group_plot(sample, freq, line, factor_table, mode)`

从 DuckDB 读取指定样本 & 频率的日度收益序列，绘制**累计净值曲线**并保存为 PNG。

| `mode` 参数          | 读取的 DuckDB 表                    | 可选`line`                      |
| ---------------------- | ----------------------------------- | --------------------------------- |
| `'evaluate'`（默认） | `{factor_table}_daily_ls`         | `ls_ret` / `long` / `short` |
| `'trade'`            | `{factor_table}_trade_daily_ret`  | `long`                          |
| `'pathway'`          | `{factor_table}_pathway_daily_ls` | `ls_ret` / `long` / `short` |

---

### `trade.py` — 交易模拟

#### `simulate_trade(factor_table, trade_freq, ...)`

真实交易模拟回测，评价因子对头部股票的选股能力。相比 `factor_analyze` 中的等权分组回测，本模块更贴近实盘，具体增加了：

- **手续费 + 滑点**：双边计算，默认单边万 2.5 手续费 + 0.1% 滑点；
- **板块过滤**：可排除创业板（300 开头）、科创板（68 开头）、北交所（4/8 开头）；
- **高价股过滤**：默认过滤收盘价 > 100 元的股票。

**参数**

| 参数                | 默认值                           | 说明                                     |
| ------------------- | -------------------------------- | ---------------------------------------- |
| `factor_table`    | —                               | 因子表名（DuckDB）                       |
| `trade_freq`      | —                               | 调仓频率（如`'月度'`）                 |
| `bench_index`     | `'000002.SH'`                  | 基准指数                                 |
| `sample`          | `'全市场'`                     | 回测样本                                 |
| `n_top`           | `5`                            | 每期持仓股票数                           |
| `is_ascending`    | `False`                        | 因子排序方向，`False` 表示因子越大越好 |
| `commission_rate` | `2.5`                          | 单边手续费（万分比）                     |
| `slippage_rate`   | `0.1`                          | 单边滑点（百分比）                       |
| `price_max`       | `100.0`                        | 高价股过滤上限（元）                     |
| `filter_boards`   | `('创业板','科创板','北交所')` | 排除的板块，传空元组不过滤               |

**输出**

- `factor_mining/{factor_table}/output/trade_holdings.csv`：每期换仓时持仓股票列表；
- DuckDB 表 `{factor_table}_trade_daily_ret`：日度净值序列（含 `long` 及 `bench_ret` 列），供 `group_plot(mode='trade')` 使用。

#### `compute_portfolio_daily_ret(stk_df, holdings, ...)`

`simulate_trade` 的内部函数，按换仓周期合并日度等权收益，在每期首日扣除**双边交易成本**（仅对实际发生换手的仓位计费）。通过 `joblib` 多线程并行处理各期，最终返回完整日度 `long` 收益序列。

---

## 数据流示意

```
Tushare API
    │
    ▼  get_data.py（增量下载）
┌─────────────────────────┐
│  DuckDB (Data/data.db)  │
│  ├── stock_bar          │  ← 日频行情
│  ├── daily_basic        │  ← 每日指标
│  ├── index_data         │  ← 指数行情
│  ├── pricing_factors    │  ← MKT/SMB/HML/UMD
│  ├── stock_betas        │  ← 四因子 Beta
│  └── stock_resids       │  ← 残差收益率
└─────────────────────────┘
    │
    ▼  factor_analyze.py
因子评估结果
  ├── summary.csv              ← IC / IR / Sharpe / 分组收益
  ├── {factor}_daily_ls        ← 日度多空收益（DuckDB）
  └── *_curve.png              ← 净值曲线图
    │
    ▼  trade.py
交易模拟结果
  ├── trade_holdings.csv       ← 每期换仓持仓记录
  └── {factor}_trade_daily_ret ← 日度净值序列（DuckDB）
```

---

## 环境配置

**Python >= 3.12**，依赖见 `pyproject.toml`：

```
pandas / numpy / joblib / matplotlib / duckdb / tqdm / tushare / scipy / TA-Lib 
```

安装：

```bash
pip install -e .
```

配置 Tushare Token（需要2000积分及以上）：

```bash
TS_TOKEN=你的token
```

---

## Star History

[![Star History Chart](https://api.star-history.com/chart?repos=ShenzhenLime/open_quant&type=date&legend=top-left&sealed_token=fUmmcQA60uDDuav0Vj66OzZoJkv4eZeI9QgmDY1LbS7lIHtneyP2qhSSmSFw_c8T6u1L04NRRZK-1wACWGNi_IlXp2rlTz5Pm5PnXgQUeGAPd8Dzj9MyNA)](https://www.star-history.com/?repos=ShenzhenLime%2Fopen_quant&type=date&legend=top-left)

**使用示例视频**：【耗时一个月，我搭建了最适合新手的完整量化框架。】 https://www.bilibili.com/video/BV1skXeBTEq3/?share_source=copy_web&vd_source=268eee2a1463962256f74e1052f0bbc1
------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

---

