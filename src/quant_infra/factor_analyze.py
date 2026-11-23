# -*- coding: utf-8 -*-
"""
因子分析模块 - IC计算、分组分析、回测。IC半衰期、多轨道评估。收益曲线。
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from quant_infra import db_utils
from quant_infra.const import *
from quant_infra.get_data import get_ins, get_index_data, get_pit_members
from quant_infra.factor_calc import winsorize
import itertools
from pathlib import Path
from tqdm import tqdm

# ==================== 2026-11 修订新增工具函数 ====================

def limit_threshold(ts_code):
    """按板块返回涨跌停幅度（百分数）。用于判断"封板买不到/卖不掉"。"""
    code = str(ts_code)
    if code.startswith(('300', '301')):
        return 20.0      # 创业板
    if code.startswith(('688', '689')):
        return 20.0      # 科创板
    if code.endswith('.BJ') or code.startswith(('4', '8')):
        return 30.0      # 北交所
    return 10.0          # 沪深主板（ST 的 5% 另行处理）


def mark_limit_flag(stk, stock_basic_names=None):
    """
    给行情表打两个标记：
      - limit_flag：当日是否封板（涨停买不到 / 跌停卖不掉）
      - days_listed：截至当日已上市的交易日数（数据起点之前的股票视为老股）
    这两个标记用于回测时剔除"实际不可能成交"的样本。
    """
    stk = stk.copy()
    lim = stk['ts_code'].map(limit_threshold)

    # ST 股涨跌停是 5%，用当前股票名称粗略识别（历史 ST 状态无接口，属已知近似）
    if stock_basic_names is not None:
        st_names = set(
            stock_basic_names.loc[
                stock_basic_names['name'].astype(str).str.contains('ST', na=False), 'ts_code'
            ]
        )
        if st_names:
            lim = lim.where(~stk['ts_code'].isin(st_names), 5.0)

    stk['limit_flag'] = stk['pct_chg'].abs() >= (lim * LIMIT_EPS)

    # 上市交易日数
    stk = stk.sort_values(['ts_code', 'trade_date'])
    stk['days_listed'] = stk.groupby('ts_code').cumcount() + 1
    first_dt = stk.groupby('ts_code')['trade_date'].transform('min')
    # 数据最早一天就已存在的股票，无法知道真实上市日，一律视为老股
    # （trade_date 在库里可能是 int 也可能是 str，统一按字符串比较，YYYYMMDD 字典序=时间序）
    start_str = str(START_DATE)[:8]
    stk.loc[first_dt.astype(str) <= start_str, 'days_listed'] = 10 ** 6
    return stk


def filter_point_in_time(df, members):
    """
    按"当期真实成分股"过滤 df。
    members: DataFrame[ym, ts_code]，ym 形如 '201601'
    """
    if members is None or members.empty:
        return df
    out = df.copy()
    out['ym'] = pd.to_datetime(out['trade_date'].astype(str), format='%Y%m%d').dt.strftime('%Y%m')
    out = out.merge(members[['ym', 'ts_code']].drop_duplicates(), on=['ym', 'ts_code'], how='inner')
    return out.drop(columns=['ym'])


def setup_chinese_font():
    """
    【2026-11 新增】挑一个系统里真实存在的中文字体，避免中文显示成方框。

    原代码硬编码 Microsoft YaHei（Windows 字体），在 macOS 上根本不存在，
    于是 matplotlib 每画一个标签就报一次 findfont 警告，图里全是豆腐块。
    """
    from matplotlib import font_manager

    candidates = ['PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 'STHeiti',
                  'Arial Unicode MS', 'Songti SC', 'Microsoft YaHei',
                  'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC']
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [c for c in candidates if c in installed] or ['sans-serif']

    plt.rcParams['font.sans-serif'] = chosen
    plt.rcParams['axes.unicode_minus'] = False
    return chosen[0]


def calc_ic(df, fac_col, ret_col):
    """
    计算因子的IC
    Args:
        df: 合并因子和收益后的因子数据 DataFrame
        fac_col: 因子列名
        ret_col: 收益列名
    Returns:
        IC DataFrame，列名为 ['trade_date', 'ic']
    """
    # 1. [关键步] 转换成长表：日期为行，股票为列
    # 这一步 Pandas 会在底层一次性完成索引重排，速度极快
    fac_wide = df.pivot(index='trade_date', columns='ts_code', values=fac_col)
    ret_wide = df.pivot(index='trade_date', columns='ts_code', values=ret_col)
    
    # 2. 先过滤股票数量不足的日期，再计算排名（避免对无效日期做无用运算）
    stock_counts = fac_wide.notnull().sum(axis=1)
    valid_dates  = stock_counts[stock_counts > MIN_IC_SIZE].index
    fac_wide = fac_wide.loc[valid_dates]
    ret_wide = ret_wide.loc[valid_dates]

    # 3. 原值转为百分比排名 (Spearman 的本质)
    # axis=1 表示在每一天（行）内部进行排名，pct=True 转化为百分比排名
    fac_rank = fac_wide.rank(axis=1, pct=True)
    ret_rank = ret_wide.rank(axis=1, pct=True)
    
    # 4. 向量化计算 Pearson 相关系数 (排名后的 Pearson 就是 Spearman)
    # corrwith 会自动对齐日期，按行计算两个矩阵的相关性
    ic_series = fac_rank.corrwith(ret_rank, axis=1)

    # reset_index() 会把原本作为“索引”的日期变成一个普通的“列”，列名可能是index，也可以是之前的索引名"trade_date"
    ic_df = ic_series.reset_index()
    ic_df.columns = ['trade_date', 'ic']

    return ic_df
def specific_group(fac, stk, group_set, bench_df, n_groups=10, pathway_delay=0, trade_days=None):
    """
    对特定分组进行评估，后续使用Joblib并行回测
    不同频率下，只是简单地取当期因子值的最后一个值进行分组调仓。
    Args:
        fac: 已按样本过滤并排序的因子数据 ['date','factor','ts_code','trade_date']
        stk: 已按样本过滤并排序的股票数据 ['date','ret','ts_code','trade_date']
        group_set: 分组集合设定，形如('全市场','日度')
        bench_df: 基准指数日收益 DataFrame，列为 ['trade_date', 'bench_ret']
        pathway_delay: 轨道延迟量（交易日数），默认0表示不延迟
        trade_days: 全部交易日的有序数组，pathway_delay>0时必须提供
        
    Returns:
        分组收益、多空收益、IC、IR、Sharpe
    """
    # fac/stk 已在 prepare_evaluate_data 中按样本过滤并预排序，此处无需重复操作

    # 轨道延迟：将日期前移 pathway_delay 个交易日后再划分周期，等效于将调仓边界后移
    if pathway_delay > 0 and trade_days is not None:
        # 通过改写日期实现推迟调仓。例如：
        # trade_days = [2026-03-01, 2026-03-02, 2026-03-03], delay = 1
        trade_day_index = pd.DatetimeIndex(trade_days)
        shifted_trade_days = pd.Series(trade_day_index, index=trade_day_index).shift(pathway_delay)
        _shift_map = shifted_trade_days.fillna(trade_day_index[0])

        # _shift_map = {2026-03-01:2026-02-28, 2026-03-02:2026-03-01, 2026-03-03:2026-03-02}
        # index 是原日期，value 是向下平移 pathway_delay 个交易日后的映射日期；超出起点的部分用首个交易日补齐
        # 结果：原本2026-03-02的数据伪装成了2026-03-01，原本2026-03-03的伪装成了2026-03-02。

        # 后续按月或周划分 Period 时，若月度划分以 2026-03-01 为边界，
        # 则边界会因为日期"名义上前移"而推迟到下一个交易日才触发。

        ## _pdate是一个序列
        fac_pdate = fac['date'].map(_shift_map)  ## 直接修改日期列，这样fac与stk的日期都被统一偏移了，后续的周期划分自然就后移了。
        stk_pdate = stk['date'].map(_shift_map)
    else:
        fac_pdate = fac['date']
        stk_pdate = stk['date']

    # 1. 获取 Pandas 频率缩写（日度 'D'、周度 'W'、月度 'M'）并生成统一的周期标签列
    p_freq = FREQ_MAP.get(group_set[1])
    if not p_freq:
        raise ValueError(f"不支持的频率: {group_set[1]}")

    period_col   = f"date_{p_freq}"
    next_ret_col = f"next_ret_{p_freq}"
    stk[period_col] = stk_pdate.dt.to_period(p_freq)
    fac[period_col] = fac_pdate.dt.to_period(p_freq)

    # 2. 非日频：需按周期聚合收益和因子；日频：数据本身已是日频，无需聚合
    if group_set[1] != '日度':
        ret_col = f"ret_{p_freq}"
        fac_col = f"factor_{p_freq}"

        # 按股票和周期聚合收益、因子，使用 **{ret_col: ...} 动态传入列名
        stk_p = (stk.dropna(subset=[period_col])
                .groupby(["ts_code", period_col], as_index=False)
                .agg(**{
                    ret_col: ("ret", lambda x: (1 + x).prod() - 1), # 复利累计收益率
                    "trade_date": ("trade_date", "max")
                }))

        fac_p = (fac.dropna(subset=[period_col])
                .groupby(["ts_code", period_col], as_index=False)
                .agg(**{
                    fac_col: ("factor", "last"), # 取最后一个值作为该周期的因子值
                    "trade_date": ("trade_date", "max")
                }))

        stk_p.sort_values(["ts_code", "trade_date"], inplace=True)
        fac_p.sort_values(["ts_code", "trade_date"], inplace=True)
        
        # 【2026-11-21 修复】把同一周期内每只股票的 trade_date 统一成"全市场该周期的最后一个交易日"。
        # 原实现用"每只股票各自的月内最后交易日"，导致停牌股把一个月拆成多个碎片截面，
        # 后续按 trade_date 透视时，几百个"只有几只股票"的假截面会混入 IC 平均，把真信号稀释掉。
        _canon = stk.groupby(period_col)["trade_date"].max()
        fac_p["trade_date"] = fac_p[period_col].map(_canon)
        stk_p["trade_date"] = stk_p[period_col].map(_canon)

        # 计算下一周期的收益（Look-ahead return）
        stk_p[next_ret_col] = stk_p.groupby("ts_code")[ret_col].shift(-1)

    else:
        # 日度：原始列名即可，无需聚合
        ret_col = 'ret'
        fac_col = 'factor'

        fac_p = fac.sort_values(['ts_code', 'trade_date'], inplace=False)
        stk_p = stk.sort_values(['ts_code', 'trade_date'], inplace=False)

        # 计算下一个交易日的收益（shift 按实际交易日顺序，不会跨过非交易日）
        stk_p[next_ret_col] = stk_p.groupby('ts_code')[ret_col].shift(-1)

    # 合并因子和收益数据（用于IC计算）
    # 用 period_col 做合并键——双方通过同一 Period 对齐，避免 trade_date 细微差异导致大量丢失
    # trade_date 取因子侧的值（已是该周/月最后交易日）
    df = (
        fac_p[["ts_code", "trade_date", period_col, fac_col]]
           .merge(stk_p[["ts_code", period_col, next_ret_col, ret_col]], on=["ts_code", period_col], how="inner")
           .dropna(subset=[fac_col, next_ret_col])
           .reset_index(drop=True)
    )

    # 计算 IC & IR（基于期间收益率去计算，与下文更具日频收益率计算划分开）
    # 必须进行过滤，确保IC计算的相关系数有效。
    # 引入一个函数，专门计算。防止pandas的apply过慢。我们直接在DataFrame上进行向量化计算。
    ic_df = calc_ic(df, fac_col, next_ret_col)

    # 计算IR（信息比率）= IC均值 / IC标准差
    ic_valid = ic_df["ic"].dropna()
    IC = float(ic_valid.mean())
    IR = np.nan
    if len(ic_valid) != 0:
        IR = float(
            IC / ic_valid.std() ## 默认为样本标准差
            ) if ic_valid.std() > 0 else np.nan
    print(f'[DEBUG] {group_set[0]}-{group_set[1]} IC={IC:.6f} IR={IR:.4f} 期数={len(ic_valid)}')
    ## 分组收益分析（看单调性）
    ## 按照当期因子值来分组（向量化分位分组，替代逐组 qcut）

    # 【2026-11 修订】剔除"建仓日根本买不到/卖不掉"的样本：
    #   涨停当日买不到、跌停当日卖不掉、上市不足 MIN_LIST_DAYS 的次新股不参与分组。
    #   实测：不剔除涨停股时，"追涨"因子会显示 +0.177%/日；剔除后立刻变成 -0.050%/日。
    df = df.copy()
    if "limit_flag" in stk.columns:
        _flags = stk[["ts_code", "trade_date", "limit_flag", "days_listed"]].drop_duplicates(
            subset=["ts_code", "trade_date"])
        df = df.merge(_flags, on=["ts_code", "trade_date"], how="left")
        n0 = len(df)
        df = df[(df["limit_flag"] != True) & (df["days_listed"].fillna(10 ** 6) >= MIN_LIST_DAYS)]
        dropped = n0 - len(df)
        if dropped > 0:
            print(f"  [{group_set[0]}-{group_set[1]}] 剔除不可成交/次新样本 {dropped:,} 行 "
                  f"({dropped / max(n0, 1) * 100:.1f}%)")
    if df.empty:
        print(f"  [{group_set[0]}-{group_set[1]}] 过滤后无样本，跳过")
        return None

    df = df.sort_values(["trade_date", "ts_code"])
    factor_rank = df.groupby("trade_date")[fac_col].rank(pct= True, method='first') # 每日因子值排名百分比，method='first'确保相同因子值的股票按出现顺序排名，rank越大因子值越高

    # 原本的是[0,1] 乘以组数10后，变成[0,10]，向上取整，就变成了1-10的分组标签。clip确保了极端值不会超过1和10。转为整数值
    df["group"] = np.ceil(factor_rank * n_groups).clip(1, n_groups).astype('Int64')

    ## --- 计算日度组合收益率，用于绘制净值曲线与计算指标LS、年化夏普（尽管是月频调仓，但以下操作保证了收益曲线是日度的） ---
    ## 【2026-11 修订】周期推进改为"整数周期 ID + 1"，修复原实现的致命 bug：
    ##   原来直接对 pd.Period 加 1 —— 日度下 Period('2022-01-14','D')+1 = 周六（无行情），
    ##   于是周五建仓的组合整段消失；而周一要作为收益日又需要"周日"分组，永远不存在。
    ##   结果：日度回测每年只剩约 190 个交易日，全部周一丢失，且与 IC 的口径不一致。
    periods_sorted = sorted(stk[period_col].dropna().unique())
    pid_map = {p: i for i, p in enumerate(periods_sorted)}

    df["pid"] = df[period_col].map(pid_map)
    df = df.dropna(subset=["pid"])
    df["pid"] = df["pid"].astype(int)

    group_map = df[["ts_code", "pid", "group"]].copy()
    group_map["hold_pid"] = group_map["pid"] + 1      # 本期分组 → 下一期持有

    # 提取所有自带日频收益率的股票明细
    daily_stk = stk[["ts_code", "trade_date", "ret", period_col]].copy()
    daily_stk["pid"] = daily_stk[period_col].map(pid_map)
    daily_stk = daily_stk.dropna(subset=["pid"])
    daily_stk["pid"] = daily_stk["pid"].astype(int)

    # 将"上期分组"与"本期收益"通过周期 ID 对齐
    daily_stk = daily_stk.merge(
        group_map[["ts_code", "hold_pid", "group"]],
        left_on=["ts_code", "pid"],
        right_on=["ts_code", "hold_pid"],
        how="inner"
    )
    if daily_stk.empty:
        print(f"  [{group_set[0]}-{group_set[1]}] 持仓与收益无法对齐，跳过")
        return None

    # 算术平均算出各持仓组每天的等权平均收益率
    daily_group_ret = daily_stk.groupby(["trade_date", "group"], as_index=False).agg(daily_ret=("ret", "mean"))

    # ---- 【2026-11 新增】按换手率扣除交易成本（原实现完全不计成本）----
    cost_per_side = TRADE_COST_BPS / 10000.0
    long_mem = group_map[group_map["group"] == n_groups].groupby("pid")["ts_code"].agg(set).to_dict()
    short_mem = group_map[group_map["group"] == 1].groupby("pid")["ts_code"].agg(set).to_dict()

    def _turnover_cost(members, pid):
        """单边成本 × 换手率；首次建仓按满仓买入口径"""
        cur = members.get(pid) or set()
        if not cur:
            return 0.0
        prev = members.get(pid - 1) or set()
        if not prev:
            return cost_per_side
        return (len(cur - prev) + len(prev - cur)) / len(cur) * cost_per_side

    cost_by_pid = {p: _turnover_cost(long_mem, p) + _turnover_cost(short_mem, p)
                   for p in sorted(set(long_mem) | set(short_mem))}

    first_day = daily_stk.groupby("hold_pid")["trade_date"].transform("min")
    daily_stk["cost"] = 0.0
    mask = daily_stk["trade_date"] == first_day
    daily_stk.loc[mask, "cost"] = daily_stk.loc[mask, "hold_pid"].map(lambda h: cost_by_pid.get(h - 1, 0.0))
    daily_cost = daily_stk.groupby("trade_date")["cost"].agg("first")

    # 计算每一天的多头和空头收益并合成全市场日度的多空收益序列
    long_daily = daily_group_ret[daily_group_ret["group"] == n_groups][["trade_date", "daily_ret"]].rename(columns={"daily_ret": "long"})
    short_daily = daily_group_ret[daily_group_ret["group"] == 1][["trade_date", "daily_ret"]].rename(columns={"daily_ret": "short"})

    daily_ls = long_daily.merge(short_daily, on="trade_date", how="inner")
    # 【2026-11 修订】多空收益扣除交易成本
    daily_ls["ls_ret"] = (daily_ls["long"] - daily_ls["short"]
                          - daily_ls["trade_date"].map(daily_cost).fillna(0.0))
    daily_ls = daily_ls.sort_values("trade_date").reset_index(drop=True)

    # Sharpe Ratio (基于日度超额收益计算，年化需乘以根号242)
    ls_valid = daily_ls["ls_ret"].dropna()
    SR = float(ls_valid.mean() / ls_valid.std() * np.sqrt(242)) if ls_valid.std() > 0 else np.nan

    # 因子值最高组和最低组的索替诺比率 (Sortino Ratio)
    def calc_sortino(ret_series):
        # 1. 截取下行部分
        downside = ret_series.clip(upper=0)
        
        # 2. 计算下行波动率（二阶矩的平方根）
        # 使用 (downside**2).mean() 而不是 .std()
        # 注意：这里分母通常用 N 而不是 N-1
        downside_deviation = np.sqrt((downside**2).mean())
        
        if downside_deviation > 0:
        # 3. 年化计算：(日均收益 / 日下行波动率) * sqrt(242)
            return float(ret_series.mean() / downside_deviation * np.sqrt(242))
        
        return np.nan

    Sortino_long = calc_sortino(daily_ls["long"])
    Sortino_short = calc_sortino(daily_ls["short"])

    # 计算各分组年化收益率（跨时间用几何平均年化，同一时间截面已用算术平均合并为 daily_ret）
    # 以 % 形式显示，如 15.23 表示 15.23%
    # 【2026-11 修订】年化改用"实际时间跨度"，不再用 242/len(x) ——
    # 原写法把"每年只有 190 个观测"当成"只覆盖了 190/242 的时间"，凭空放大 27%。
    _dates = np.sort(daily_group_ret['trade_date'].unique())
    _span_years = max((pd.to_datetime(str(_dates[-1])) - pd.to_datetime(str(_dates[0]))).days / 365.25, 1e-6)
    group_stats = daily_group_ret.groupby('group', as_index=False).agg(
        group_ret=('daily_ret', lambda x: ((1 + x).prod() ** (1 / _span_years) - 1) * 100)
    )

    daily_ls = daily_ls.merge(bench_df, on=['trade_date'], how='inner')  ## 可能会有空值，留到后面再处理。保留日期序列的完整性

    # 组装为一个扁平的字典，便于最后在 joblib 中直接 pd.DataFrame(results) 组合成一张大表
    result_dict = {
        '样本': group_set[0],
        '频率': group_set[1],
        '分组IC': round(IC, 2),
        '分组IR': round(IR, 2),
        '多空夏普比率': round(SR, 2),
        'Top组索替诺比率': round(Sortino_long, 2),
        'Bottom组索替诺比率': round(Sortino_short, 2),
        ## 以下不会在summary中显示
        '轨道': pathway_delay,
        'daily_ls': daily_ls[['trade_date', 'ls_ret', 'long', 'short', 'bench_ret']], # 同时存储多空收益和纯多头、纯空头收益、基准收益
        'ic_series': ic_df[['trade_date', 'ic']]
    }

    # 将各分组平均收益也加入上述字典
    for g, val in zip(group_stats["group"], group_stats["group_ret"]):
        result_dict[f"Group_{g}_ret"] = f"{round(float(val), 2)}%"
        
    return result_dict

def prepare_evaluate_data(factor_table, freq=None, bench_index='000002.SH', trade_freq = None, other_name=None, samples=None):
    """因子评估数据预处理（加载因子/行情/基准，过滤样本与调仓频率）

    Args:
        factor_table(str): 因子表名，如 'spec_vol',数据库中存储的表名必须和factor_mining下对应的因子文件夹名一致
        freq(str): 在evaluate_factor中指因子本来的频率，用于检验比因子更低频的调仓频率的回测表现；
        trade_freq(str): 调仓频率，如 '日度'、'周度'、'月度'
        在evaluate_pathway中指调仓频率（如 '日度'、'周度'、'月度'），为了观察具体几号调仓是否对结果有极大影响
        other_name(str): 如果因子表中列名不是默认的 'factor'，则需要指定
        samples(str or list): 指定样本，如 '全市场' 或 ['中证800', '全市场']，默认None表示全部样本。

    Returns:
        tuple: (sample_fac, sample_stk, bench_df, combinations, trade_days) 或 None
    """
    try:
        fac = db_utils.read_sql(f"SELECT * FROM {factor_table}")
        if other_name:
            fac.rename(columns={other_name: "factor"}, inplace=True)
        fac["date"] = pd.to_datetime(fac["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    except Exception as e:
        print(f'错误：无法读取因子表 {factor_table}: {e}')
        return None

    stk = db_utils.read_sql("SELECT ts_code, trade_date, pct_chg FROM stock_bar")
    stk["date"] = pd.to_datetime(stk["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    stk["ret"] = stk["pct_chg"] / 100.0
    # 【2026-11 修订】原来是全样本 3σ 缩尾（用到了全样本均值/标准差，含未来信息）。
    # 改为"按交易日截面 1%/99% 分位缩尾"：只影响当日截面，不引入未来信息。
    stk["ret"] = stk.groupby("trade_date")["ret"].transform(
        lambda x: x.clip(x.quantile(0.01), x.quantile(0.99))
    )

    # 【2026-11 修订】标记涨跌停 + 上市交易日数，供回测剔除"不可能成交"的样本
    stock_basic_names = None
    try:
        stock_basic_names = db_utils.read_sql("SELECT ts_code, name FROM stock_basic")
    except Exception:
        pass
    stk = mark_limit_flag(stk, stock_basic_names)

    ## 指定样本，则不进行筛选.但频率还是要测
    if samples is not None:
        sample_filter = [samples] if isinstance(samples, str) else samples
        active_samples = {k: v for k, v in INDEX_NAME_TO_CODE.items() if k in sample_filter}
    else:
        active_samples = INDEX_NAME_TO_CODE

    ## 指定频率，则不进行多频率遍历
    if trade_freq is not None:
        # 直接固定为单一 (sample, trade_freq) 组合，跳过笛卡尔积
        combinations = [(s, trade_freq) for s in active_samples]
    else:
        # 如果trade_freq 未指定，则根据因子频率freq进行多频率遍历
        freq_priority = {'日度': 1, '周度': 2, '月度': 3}
        ## 只保留 freq 及以上频率
        valid_freqs = {
            name: code for name, code in FREQ_MAP.items()
            if freq_priority.get(name, 99) >= freq_priority.get(freq, 0)
        }
        combinations = list(itertools.product(active_samples, valid_freqs)) # 生成 (sample, freq) 的笛卡尔积组合列表

    stk_sorted = stk.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    ## 传入df，形成样本与股票因子、收益率的映射，在 specific_group 中通过样本名称直接获取对应的因子和股票数据，无需每次都进行过滤
    sample_fac: dict = {}
    sample_stk: dict = {}

    for sample_name, index_code in active_samples.items():
        if sample_name == '全市场':
            sample_fac[sample_name] = fac.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
            sample_stk[sample_name] = stk_sorted
        else:
            # 【2026-11 修订】优先用"历史成分股"(point-in-time)，避免幸存者偏差。
            # 旧做法是拿"最近一个月的成分股"去回溯 2016 年 —— 用今天的名单做历史回测，
            # 结果必然偏乐观（当年在指数里、后来被剔除的股票全被你排除了）。
            members = None
            if USE_POINT_IN_TIME_INDEX:
                try:
                    members = get_pit_members(index_code)
                except Exception as e:
                    print(f'  ⚠️ 获取历史成分股失败：{e}')

            if members is not None and not members.empty:
                sample_fac[sample_name] = (
                    filter_point_in_time(fac, members)
                    .sort_values(['ts_code', 'trade_date']).reset_index(drop=True))
                sample_stk[sample_name] = (
                    filter_point_in_time(stk_sorted, members)
                    .sort_values(['ts_code', 'trade_date']).reset_index(drop=True))
                print(f'  ✅ {sample_name} 使用历史成分股（每月快照）')
            else:
                print(f'  ⚠️ {sample_name} 退回"最新成分股"口径，存在幸存者偏差，结论需打折扣')
                ins_path = Path(f'./Data/Metadata/{index_code}_ins.csv')
                constituent_stocks = set(pd.read_csv(ins_path)['con_code'].unique()) if ins_path.exists() else get_ins(index_code)
                sample_fac[sample_name] = fac[fac['ts_code'].isin(constituent_stocks)].sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
                sample_stk[sample_name] = stk_sorted[stk_sorted['ts_code'].isin(constituent_stocks)].reset_index(drop=True)

    bench_raw = get_index_data(bench_index)
    bench_raw['bench_ret'] = bench_raw['pct_chg'] / 100.0
    bench_df = bench_raw[['trade_date', 'bench_ret']].copy()

    trade_days = np.sort(stk['date'].dropna().unique())

    return sample_fac, sample_stk, bench_df, combinations, trade_days

def evaluate_factor(factor_table, fac_freq, bench_index='000002.SH', other_name=None, samples=None, n_groups=10):
    """
    因子评估主流程
    
    算法逻辑：
    1. 读取因子数据
    2. 调用 specific_group 计算各种设定组合（样本、频率）下的分组收益、多空收益、IC等指标
    3. 输出评价结果至CSV
    
    Args:
        factor_table(str): 因子表名（DuckDB中的表名，如'week_factor'）
        fac_freq(str): 因子的频率
        bench_index(str): 基准指数代码（默认'000002.SH'，全A指数）
        other_name(str): 因子列的原始名称（默认None，如果提供则重命名为'factor'）
        samples(list|str|None): 限定回测的样本，如 '全市场' 或 ['全市场','中证1000']，默认None表示全部
        n_groups(int): 分组组数（默认10组）
    """
    prepared = prepare_evaluate_data(factor_table=factor_table, freq=fac_freq, bench_index=bench_index, other_name=other_name, samples=samples)  # 这里不传trade_freq，表示在prepare_evaluate_data中不限定频率，进行多频率准备，具体评估时再根据组合设定进行选择
    if prepared is None:
        return None
    sample_fac, sample_stk, bench_df, combinations, _ = prepared

    print("开始评估因子的表现...")
    results = Parallel(n_jobs=-1)(
        delayed(specific_group)(sample_fac[combo[0]], sample_stk[combo[0]], combo, bench_df, n_groups)
        for combo in combinations  ## 不加tqdm，因为tqdm在单核开始工作就算进度，导致在单核还在计算时，进度就满了
    )
    print("不同分组下的因子评估完成，正在输出结果...")
    results = [result for result in results if result is not None]
    results = pd.DataFrame(results)
    
    #确保回测的根目录存在
    output_path = Path("factor_mining") / factor_table / "output"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 提取daily_ls数据并写入数据库，原本只是在df的单元格里。现在取出，并增加样本和频率标识
    daily_ls_list = []
    for idx, row in results.iterrows():
        df_daily = row['daily_ls'].copy()
        df_daily['样本'] = row['样本']
        df_daily['频率'] = row['频率']
        daily_ls_list.append(df_daily)
    
    daily_ls_combined = pd.concat(daily_ls_list, ignore_index=True)
    db_utils.write_to_db(daily_ls_combined, f'{factor_table}_daily_ls', save_mode='replace')

    # 提取 ic_series 数据并写入数据库，原理与 daily_ls 类似
    ic_series_list = []
    for idx, row in results.iterrows():
        df_ic = row['ic_series'].copy()
        df_ic['样本'] = row['样本']
        df_ic['频率'] = row['频率']
        ic_series_list.append(df_ic)

    ic_series_combined = pd.concat(ic_series_list, ignore_index=True)
    db_utils.write_to_db(ic_series_combined, f'{factor_table}_ic_series', save_mode='replace')

    # 提取除daily_ls、ic_series、轨道之外的指标，并导出为csv
    summary = results.drop(columns=['daily_ls', 'ic_series', '轨道'])

    # 导出csv
    summary.to_csv(f"{output_path}/summary.csv", index=False, encoding='utf-8-sig')

    print(f'因子评估完成，结果已保存到 {output_path}/summary.csv')


def evaluate_factor_pathways(factor_table, trade_freq, n_pathways, line, sample='全市场', bench_index='000002.SH', other_name=None, n_groups=10):
    """
    多轨道因子评估 - 在不同建仓日期偏移下评估因子的稳健性

    通过将周期划分边界逐日偏移，模拟从不同交易日开始建仓的效果。
    每条轨道复用 specific_group 的完整评估逻辑，最终聚合各轨道指标。

    Args:
        factor_table(str): 因子表名
        trade_freq(str): 调仓频率，如 '日度'、'周度'、'月度'(无需另外设置因子本身的频率)
        n_pathways(int): 轨道数量（如 20 表示偏移 0~19 个交易日）
        sample(str): 回测样本，如 '全市场'、'中证1000'
        bench_index(str): 基准指数代码
        other_name(str): 因子列原始名称
        n_groups(int): 分组组数

    Returns:
        pd.DataFrame: pathway_summary
    """
    prepared = prepare_evaluate_data(factor_table=factor_table, trade_freq=trade_freq, bench_index=bench_index, other_name=other_name, samples=sample)
    if prepared is None:
        return None
    sample_fac, sample_stk, bench_df, combinations, trade_days = prepared

    combo = combinations[0]  # 输入sample和调仓频率 trade_freq 。由prepare_evaluate_data 保证此处取出的是 (sample, trade_freq)
    all_tasks = [(combo, delay_day) for delay_day in range(n_pathways)]

    print(f"开始多轨道因子评估（样本={sample}，频率={trade_freq}，{n_pathways} 条轨道）...")
    results = Parallel(n_jobs=-1)(
        delayed(specific_group)(
            sample_fac[sample], sample_stk[sample], combo, bench_df, n_groups,
            pathway_delay=delay_day, trade_days=trade_days)    for combo, delay_day in tqdm(all_tasks)
    )
    print("多轨道评估完成，正在输出结果...")
    results = [result for result in results if result is not None]
    all_df = pd.DataFrame(results)

    output_path = Path("factor_mining") / factor_table / "output"
    output_path.mkdir(parents=True, exist_ok=True)

    # 写入 daily_ls（含轨道编号）
    daily_ls_list = []
    for _, row in all_df.iterrows():
        df_daily = row['daily_ls'].copy()
        df_daily['样本'] = row['样本']
        df_daily['频率'] = row['频率']
        df_daily['轨道'] = row['轨道']
        daily_ls_list.append(df_daily)
    db_utils.write_to_db(pd.concat(daily_ls_list, ignore_index=True),f'{factor_table}_pathway_daily_ls', save_mode='replace')

    # 写入 ic_series（含轨道编号）
    ic_series_list = []
    for _, row in all_df.iterrows():
        df_ic = row['ic_series'].copy()
        df_ic['样本'] = row['样本']
        df_ic['频率'] = row['频率']
        df_ic['轨道'] = row['轨道']
        ic_series_list.append(df_ic)
    db_utils.write_to_db(pd.concat(ic_series_list, ignore_index=True),f'{factor_table}_pathway_ic_series', save_mode='replace')

    summary = all_df.drop(columns=['daily_ls', 'ic_series'])
    summary.to_csv(output_path / "pathway_summary.csv", index=False, encoding='utf-8-sig')
    print(f'多轨道因子评估完成，结果已保存到 {output_path}/pathway_summary.csv')

    pathway_plot(sample, trade_freq, line, factor_table)

    return summary
def group_plot(sample, freq, line, factor_table, mode='evaluate', pathway=None):
    """绘制特定样本和频率的多空收益净值曲线。
    默认为分组回测，支持特定轨道、模拟交易。

    Args:
        mode: 'evaluate' 读 {factor_table}_daily_ls；
              'trade'    读 {factor_table}_trade_daily_ret；
              'pathway'  读 {factor_table}_pathway_daily_ls（需同时指定 pathway 参数）
        pathway(int|None): 轨道编号，mode='pathway' 时生效
    """
    setup_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False
    try:
        if mode == 'pathway':
            tbl_name = f"{factor_table}_pathway_daily_ls"
            filter_set = f"样本 = '{sample}' AND 频率 = '{freq}' AND 轨道 = {pathway}"
        elif mode == 'trade':
            tbl_name = f"{factor_table}_trade_daily_ret"
            filter_set = f"样本 = '{sample}' AND 频率 = '{freq}'"
        else:
            tbl_name = f"{factor_table}_daily_ls"
            filter_set = f"样本 = '{sample}' AND 频率 = '{freq}'"

        df = db_utils.read_sql(f"""
            SELECT trade_date, {line}, bench_ret FROM {tbl_name}
            WHERE {filter_set}
            ORDER BY trade_date
        """)
        df['trade_date'] = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d', errors='coerce')
        # 【2026-11 修订】去掉对净值序列的全局 3σ 缩尾：
        # 一是它用全样本统计量（含未来信息），二是多空序列的极端日恰恰是真实风险，不该被抹平
        ## 计算净值，采用复利
        df['net_value'] = (1 + df[line]).cumprod()
        df['net_value_bench'] = (1 + df['bench_ret']).cumprod()

        # --- 计算绩效指标 ---
        line_ret = df[line].dropna()
        n = len(line_ret)

        # 【2026-11 修订】年化按"实际时间跨度"折算，避免天数缺失导致的失真
        # trade_date 可能是 str / int / Timestamp，统一用 pd.to_datetime 兜住
        _t0 = pd.to_datetime(df['trade_date'].iloc[0])
        _t1 = pd.to_datetime(df['trade_date'].iloc[-1])
        _span_days = max((_t1 - _t0).days, 1)
        _years = max(_span_days / 365.25, 1e-6)
        ann_ret         = df['net_value'].iloc[-1] ** (1 / _years) - 1
        ann_bench       = df['net_value_bench'].iloc[-1] ** (1 / _years) - 1
        # 【2026-11 修订】多空组合本身就是超额收益，不能再减基准（原来减了一次，
        # 等于把基准的跌幅加回到策略收益上：基准 -4.6% 时会凭空多算 4.6%）
        excess_ann      = ann_ret
        vol             = line_ret.std() * np.sqrt(242)
        ## 最大回撤，就是距离先前累积净值最大值的距离，除以先前累积净值的最大值，得到百分比形式的回撤。然后取所有时间点的最大回撤（取负值前的最小值）。
        dd_series       = (df['net_value'] - df['net_value'].cummax()) / df['net_value'].cummax()
        max_dd          = -dd_series.min()
        max_dd_date     = df['trade_date'].iloc[dd_series.idxmin()]
        calmar         = excess_ann / max_dd if max_dd > 0 else np.nan

        # 将指标保留两位小数，并添加百分号
        excess_ann_str = f"{round(excess_ann * 100, 2)}%"
        vol_str        = f"{round(vol * 100, 2)}%"
        max_dd_str     = f"{round(max_dd * 100, 2)}%"
        calmar_str     = f"{round(calmar, 2)}" if not np.isnan(calmar) else "N/A"

        ## 两行一列。面向对象的画图方式。上图是净值曲线，下图是绩效指标表格。gridspec_kw 用于调整两行的高度比例，使得净值曲线占比更大。
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7),
                                       gridspec_kw={'height_ratios': [2, 0.4]}) # 上图占比更大

        # 上图：净值曲线，起始为 1；副坐标轴显示策略/基准相对净值
        ax1.plot(df['trade_date'], df['net_value'], label=f'{sample} - {freq}', color='blue')
        ax1.plot(df['trade_date'], df['net_value_bench'], label='基准净值', color='red')
        ax1.set_title(f'{sample} - {freq} {line}净值曲线')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('净值')
        ax1.legend(loc='upper left')  ## 图例
        ax1.grid(alpha=0.3)  ## 网格线

        # 标注最大回撤发生日期：竖线 + 顶部文字（固定在轴坐标系，避免与曲线重叠）
        ax1.axvline(max_dd_date, color='orange', linestyle='--', linewidth=1, alpha=0.8)
        ax1.text(
            max_dd_date, 0.98,             # X 是日期，Y 是 0.98 (代表高度的 98%)
            f' 最大回撤\n {max_dd_date.strftime("%Y-%m-%d")}',
            transform=ax1.get_xaxis_transform(), # 核心：X轴随数据动，Y轴固定在比例位置
            va='top', ha='left', 
            fontsize=12, color='orange', fontweight='bold'
        )

        ax1_r = ax1.twinx()
        relative_nav = df['net_value'] / df['net_value_bench']
        ax1_r.plot(df['trade_date'], relative_nav, label='策略/基准', color='green', linewidth=1,alpha=0.6)
        ax1_r.set_ylabel('相对净值')
        ax1_r.legend(loc='upper right')  ## 副坐标轴图例

        # 底部：绩效指标表格
        ax2.axis('off')
        tbl = ax2.table(
            cellText=[[excess_ann_str, vol_str, max_dd_str, calmar_str]],
            colLabels=['超额年化收益', '年化波动率', '最大回撤', 'Calmar比率'],
            loc='center',
            cellLoc='center',
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(12)
        tbl.scale(1, 2.2) ## 拉伸表格高度

        plt.tight_layout()  # 调整子图之间的间距

        output_path = Path("factor_mining") / factor_table / "output"
        output_path.mkdir(parents=True, exist_ok=True)

        suffix = f'_pathway{pathway}' if mode == 'pathway' else ''
        plt.savefig(output_path / f'{sample}_{freq}_{line}_{mode}{suffix}_curve.png')
        plt.close()

    except Exception as e:
        print(f'错误：无法绘制{sample} - {freq}的{line}收益曲线: {e}')
def pathway_plot(sample, freq, line, factor_table):
    """绘制多轨道最优/平均/最差累积超额收益对比图，并标注最优与最差轨道编号"""
    setup_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False
    try:
        df = db_utils.read_sql(f"""
            SELECT trade_date, {line}, bench_ret, 轨道
            FROM {factor_table}_pathway_daily_ls
            WHERE 样本 = '{sample}' AND 频率 = '{freq}'
            ORDER BY trade_date
        """)
        df['trade_date'] = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d', errors='coerce')
        df['excess'] = df[line] - df['bench_ret']

        # 每条轨道的累计超额收益(复利)，pivot成宽格式，行是日期，列是轨道编号，值是累计超额收益
        excess_wide = df.pivot_table(index='trade_date', columns='轨道', values='excess')
        # 默认都是 “按列（axis=0）” 进行累积乘积，得到每条轨道的累计超额收益曲线。最后减1。
        cum_excess = (1 + excess_wide).cumprod() - 1

        final_vals = cum_excess.iloc[-1]
        best_pathway  = int(final_vals.idxmax())
        worst_pathway = int(final_vals.idxmin())
        avg_cum = cum_excess.mean(axis=1)

        fig, ax1 = plt.subplots(figsize=(13, 6))

        # 最差到最优的填充区间
        ax1.fill_between(cum_excess.index,
                         cum_excess[worst_pathway], cum_excess[best_pathway],
                         alpha=0.12, color='gray')

        ax1.plot(cum_excess.index, cum_excess[best_pathway],
                 color='#333333', linewidth=1.2, label=f'最优情形累计超额收益（轨道 {best_pathway}）')
        ax1.plot(cum_excess.index, avg_cum,
                 color='red', linewidth=2.0, label='平均累计超额收益')
        ax1.plot(cum_excess.index, cum_excess[worst_pathway],
                 color='#AAAAAA', linewidth=1.2, label=f'最差情形累计超额收益（轨道 {worst_pathway}）')

        # 标注最终累计超额收益（转为百分比）
        last_date = cum_excess.index[-1]
        summary_text = (f'最优: {cum_excess[best_pathway].iloc[-1]*100:.1f}% (轨道 {best_pathway})  |  '
                        f'最差: {cum_excess[worst_pathway].iloc[-1]*100:.1f}% (轨道 {worst_pathway})')
        # x=0.02 表示距离左边缘 2% 的位置
        # y=0.98 表示距离底边缘 98% 的位置（即顶部）
        ax1.text(0.5, 1.05,
                 summary_text,transform=ax1.transAxes,
                 va='bottom', ha='center', fontsize=12, color='#333333', fontweight='bold')

        ax1.axhline(0, color='gray', linewidth=0.8)
        ax1.set_title(f'{sample} - {freq}  多轨道累计超额收益（{line}）')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('累计超额收益')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v*100:.0f}%'))
        ax1.legend(loc='upper left')
        ax1.grid(axis='y', alpha=0.4)

        plt.tight_layout()

        output_path = Path("factor_mining") / factor_table / "output"
        output_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path / f'{sample}_{freq}_{line}_pathway_curve.png')
        plt.close()

    except Exception as e:
        print(f'错误：无法绘制{sample} - {freq}的轨道对比图: {e}')


def ic_plot(sample, freq, factor_table):
    """绘制特定样本和频率的IC序列柱状图及IC累积值曲线"""
    setup_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False
    try:
        ic_df = db_utils.read_sql(f"""
            SELECT trade_date, ic FROM {factor_table}_ic_series
            WHERE 样本 = '{sample}' AND 频率 = '{freq}'
            ORDER BY trade_date
        """)
        ic_df['trade_date'] = pd.to_datetime(ic_df['trade_date'].astype(str), format='%Y%m%d', errors='coerce')
        ic_mean = ic_df['ic'].mean()
        ic_df['ic_cumsum'] = ic_df['ic'].cumsum()

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), gridspec_kw={'height_ratios': [1, 1.2]})

        colors = ['red' if v >= 0 else 'green' for v in ic_df['ic']]

        # 计算日期之间的中位数间隔（天数）
        delta = (ic_df['trade_date'].diff().median()).days
        # 如果间隔是0（比如同一个日期），给个默认值1
        bar_width = max(delta * 0.8, 1) 

        # 绘图时使用动态宽度
        ax1.bar(ic_df['trade_date'], ic_df['ic'], color=colors, width=bar_width, label='IC')
        ax1.axhline(ic_mean, color='black', linestyle='--', linewidth=1, label=f'均值 {ic_mean:.3f}')
        ax1.axhline(0, color='gray', linestyle='-', linewidth=0.8)
        ax1.set_title(f'{sample} - {freq} IC序列')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('IC')
        ax1.legend()
        ax1.grid(alpha=0.4)

        ax2.plot(ic_df['trade_date'], ic_df['ic_cumsum'], color='blue', linewidth=1.2, label='IC累积值')
        ax2.set_title(f'{sample} - {freq} IC累积值')
        ax2.set_xlabel('日期')
        ax2.set_ylabel('IC累积值')
        ax2.legend()
        ax2.grid(alpha=0.4)

        plt.tight_layout()

        output_path = Path("factor_mining") / factor_table / "output"
        output_path.mkdir(parents=True, exist_ok=True)

        plt.savefig(output_path / f'{sample}_{freq}_ic.png')
        plt.close()

    except Exception as e:
        print(f'错误：无法绘制{sample} - {freq}的IC序列: {e}')


def cal_single_lag(fac_rank, ret_wide, valid_dates, lag):
    """ic_half_life 的 joblib 并行工作单元：计算单个滞后期的 Rank IC 均值,区别于cal_ic,这里输入的是排好序的因子值"""
    ret_shifted = ret_wide.shift(-lag).loc[valid_dates]
    ret_rank = ret_shifted.rank(axis=1, pct=True)
    return lag, float(fac_rank.corrwith(ret_rank, axis=1).mean())

def ic_half_life(factor_table, max_lag=200, other_name=None):
    """
    计算“日频”因子在全样本下不同滞后期的 Rank IC，绘制 IC 衰减图并标注半衰期。
    Args:
        factor_table (str): 因子表名（DuckDB 中的表名）
        max_lag (int): 最大滞后期数，默认 200 个交易日
        other_name (str|None): 因子列的原始名称，若非 'factor' 则在此指定

    Returns:
        pd.DataFrame: columns=['lag', 'ic']，各滞后期 Rank IC 均值
    """
    setup_chinese_font()
    plt.rcParams['axes.unicode_minus'] = False

    # 1. SQL 合并因子与股票日收益（一次 I/O，无额外 lag 列）
    fac_col = other_name if other_name else 'factor'
    sql = f"""
        SELECT
            f.ts_code,
            f.trade_date,
            f.{fac_col} AS factor,
            s.pct_chg / 100.0 AS ret
        FROM {factor_table} f
        JOIN stock_bar s USING (ts_code, trade_date)
    """
    df = db_utils.read_sql(sql)

    # 2. 转宽表；因子排名只算一次，收益宽表保留完整以支持 shift
    fac_wide = df.pivot(index='trade_date', columns='ts_code', values='factor')
    ret_wide = df.pivot(index='trade_date', columns='ts_code', values='ret')

    stock_count = fac_wide.notnull().sum(axis=1)
    valid_dates = stock_count[stock_count >= MIN_IC_SIZE].index
    fac_rank = fac_wide.loc[valid_dates].rank(axis=1, pct=True)

    # 3. 并行计算各 lag 的 Rank IC 均值，tqdm 显示完成进度
    # return_as='generator_unordered' 避免 joblib 默认的 return_as='list' 导致的 “内存” 占用过高问题，尤其是在 max_lag 较大时。这样每个完成的任务都会立即返回结果，而不是等所有任务完成后一次性返回。
    raw = Parallel(n_jobs=-1, return_as='generator_unordered')(
        delayed(cal_single_lag)(fac_rank, ret_wide, valid_dates, lag)
        for lag in range(1, max_lag + 1)
    )
    ## 这里的 tqdm 是在“收快递”
    ic_list = [{'lag': lag, 'ic': ic} for lag, ic in tqdm(raw, total=max_lag, desc='计算 IC 衰减')]
    # 然后排序
    ic_decay_df = pd.DataFrame(ic_list).sort_values('lag').reset_index(drop=True)

    # 4. 半衰期：首次 |IC| ≤ |IC(lag=1)| / 2 的滞后期
    ic_1 = ic_decay_df.loc[0, 'ic']
    half_life = None
    if not (np.isnan(ic_1) or ic_1 == 0):
        mask = ic_decay_df['ic'].abs() <= abs(ic_1) / 2 
        #得到一串像 [False, False, True, True...] 这样的东西。True 代表这一天的因子能力已经“过半衰期”了
        if mask.any(): 
        #只要 mask 里面有至少一个 True，它就返回 True；如果全是 False，它就返回 False。
            half_life = int(ic_decay_df.loc[mask.idxmax(), 'lag'])  # idxmax()返回值最大的索引，也就是第一个True（1）出现的位置对应的 lag 值

    # 5. 绘图
    fig, ax = plt.subplots(figsize=(12, 8))
    ic_pct = ic_decay_df['ic'] * 100

    ax.plot(ic_decay_df['lag'], ic_pct, color='steelblue', linewidth=1.5, label='Rank IC 均值')
    ax.axhline(0, color='gray', linestyle='-', linewidth=0.8)

    # 半值水平基准线
    half_val_pct = ic_1 / 2 * 100
    ax.axhline(half_val_pct, color='orange', linestyle='--', linewidth=1,
               label=f'0.5IC = {half_val_pct:.2f}%')

    # 半衰期竖线 + 标注
    if half_life is not None:
        hl_ic_pct = float(ic_decay_df.loc[ic_decay_df['lag'] == half_life, 'ic'].values[0]) * 100
        ax.axvline(half_life, color='red', linestyle='--', linewidth=1.2)
        y_offset = max(abs(ic_1 * 100) * 0.15, 0.2) * np.sign(ic_1) 
        ## np.sign(ic_1) 如果初始 IC 是正的，文字就往上跳（+）；如果初始 IC 是负的（因子反向有效），文字就往下跳（-），始终保持在曲线的“外侧”
        ax.annotate(
            f'半衰期 = {half_life} 天',
            xy=(half_life, hl_ic_pct),
            xytext=(half_life + max(1, max_lag // 12), hl_ic_pct + y_offset),
            fontsize=10,
            color='red',
            arrowprops=dict(arrowstyle='->', color='red', lw=1.2),
        )
        print(f'IC 半衰期（首次降至初始 IC 一半）：{half_life} 天')
    else:
        print(f'在 max_lag={max_lag} 范围内未找到 IC 半衰期，可适当增大 max_lag')

    ax.set_title(f'Rank IC 衰减图  [{factor_table} 全市场-日频]')
    ax.set_xlabel('滞后期（交易日）')
    ax.set_ylabel('Rank IC 均值')
    ax.yaxis.set_major_formatter('{x:.0f}%')
    ax.set_xticks(range(0, max_lag + 1, 10))
    ax.set_xticklabels(range(0, max_lag + 1, 10))
    ax.legend()
    ax.grid(axis='y', alpha=0.5)
    plt.tight_layout()

    output_path = Path("factor_mining") / factor_table / "output"
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = output_path / 'ic_half_life.png'
    plt.savefig(save_path)
    plt.close()
    print(f'IC 衰减图已保存至 {save_path}')
    return


