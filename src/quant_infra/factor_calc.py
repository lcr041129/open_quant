import pandas as pd
import numpy as np
import os
from joblib import Parallel, delayed
from tqdm import tqdm
from quant_infra import db_utils, get_data
from quant_infra.const import *   # 2026-11 新增：BETA_WINDOW / BETA_MIN_OBS 等参数
from datetime import datetime, timedelta

#按日期计算定价因子   
# 定义单日计算函数
def calc_single_pricing_factors(trade_date, day_df):
    """计算单个交易日的定价因子
    return:dict 包含 trade_date, MKT, SMB, HML, UMD
    """
    # 过滤有效数据
    valid_data = day_df.dropna(subset=['pct_chg'])
    
    if len(valid_data) < 9:  # 至少需要9只股票才能分3组
        return None
        
    ## MKT因子：当日所有股票的平均收益率
    mkt_factor = valid_data['pct_chg'].mean()
    
    factors_dict = {'SMB': np.nan, 'HML': np.nan, 'UMD': np.nan}
    # 配置格式: (因子名称, 排序基于的列名, 是否反转计算_即用低组减去高组)
    factor_configs = [
        ('SMB', 'month_mv', True),   # 小减大 (前33% - 后33%) 
        ('HML', 'month_pb', True),   # 价值减成长 (低PB即前33% - 高PB即后33%)
        ('UMD', 'month_ret', False)  # 赢家减输家 (高收益即后33% - 低收益即前33%)
    ]
    
    for factor_name, col, low_minus_high in factor_configs:
        sub_data = valid_data.dropna(subset=[col])
        if len(sub_data) >= 3:
            sub_data = sub_data.sort_values(col)
            n_third = len(sub_data) // 3
            ret_low = sub_data.iloc[:n_third]['pct_chg'].mean()
            ret_high = sub_data.iloc[-n_third:]['pct_chg'].mean()
            # low_minus_high 为 True 时：用 低组（前33%） 减 高组（后33%）
            factors_dict[factor_name] = (ret_low - ret_high) if low_minus_high else (ret_high - ret_low)
    
    return {
        'trade_date': int(trade_date),
        'MKT': mkt_factor,
        **factors_dict  ## 字典解包
    }
def compute_pricing_factors():
    """
    计算定价因子（MKT、SMB、HML、UMD）
    依据 README 中定价因子计算部分的步骤：
    1. SMB: 上一月底的流动市值排名后三分之一股票组合的收益减去前三分之一股票组合的收益
    2. HML: 上一月底按账面市值比前三分之一股票组合的收益减去后三分之一股票组合的收益
    3. UMD: 上一月底按当月累积收益排名前三分之一股票组合的收益减去后三分之一股票组合的收益
    4. MKT: 当日所有股票的平均收益率
    """    
    dates_to_download = get_data.get_dates_todo('pricing_factors')

    if not dates_to_download:
        print("定价因子数据已是最新")
        return 
    
    print('开始计算新的定价因子')
    # 过滤出需要计算的日期，由于是几个定价因子都是依据上一个月末的数据算的，所以要有“上个月第一个天————最新日期的完整数据”
    # 获得上一个月第一天的方式与get_ins中的一样
    last_day_of_last_month = pd.to_datetime(str(dates_to_download[0]), format='%Y%m%d').replace(day=1) - timedelta(days=1)
    first_month_date_str = last_day_of_last_month.replace(day=1).strftime('%Y%m%d')
    last_date = dates_to_download[-1]

    # 使用 SQL 直接合并股票数据和财务数据
    query = f"""
    SELECT b.ts_code, b.trade_date, b.pct_chg, d.total_mv, d.pb
    FROM stock_bar b
    INNER JOIN daily_basic d 
    ON b.ts_code = d.ts_code AND b.trade_date = d.trade_date
    WHERE b.trade_date >= '{first_month_date_str}' AND b.trade_date <= '{last_date}'
    """
    df = db_utils.read_sql(query)

    if len(df) == 0:
        print('daily_basic和 stock_bar 合并后没有数据，检查两表的最新数据是否下载成功')
        return

    # 3. 添加年月标识（用于分组，基于trade_date）
    df['date'] = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d', errors='coerce')
    df['year_month'] = df['date'].dt.to_period('M')
    
    df = df.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    # 1. 先计算出每只股票每个月唯一的指标（月度表）
    monthly_df = df.groupby(['ts_code', 'year_month']).agg({
        # 【2026-11 修订】月收益改为复利累乘：原来直接 sum 日涨跌幅，
        # 在高波动月份会系统性低估/高估真实月度收益（差额是二阶项，但没理由留着）
        'pct_chg': lambda x: ((1 + x / 100.0).prod() - 1) * 100,
        'total_mv': 'last',
        'pb': 'last'
    }).reset_index()

    # 2. monthly_df 已经是原有的df按月聚合的表了，也就是所有股票，每月一行。
    # 现在对它进行按股票分组，为每个股票的全部月数据，进行 shift(1) 才是真正的上个月，得到上月末的指标值
    # 这样计算定价因子时才是真正的用的上月末数据，不会出现未来数据问题
    # 必须先按股票和时间排序，再按股票分组 shift
    monthly_df = monthly_df.sort_values(['ts_code', 'year_month'])
    monthly_df['month_ret'] = monthly_df.groupby('ts_code')['pct_chg'].shift(1)
    monthly_df['month_mv'] = monthly_df.groupby('ts_code')['total_mv'].shift(1)
    monthly_df['month_pb'] = monthly_df.groupby('ts_code')['pb'].shift(1)
    ## 注意：这里的 month_ret、month_mv、month_pb 都是上月末的值了，后续计算定价因子时就不会有未来数据问题了
    ## 也可以用monthly_df['target_month'] = monthly_df['year_month'] + 1，后续用target_month来merge，但直接shift(1)更简单直接

    # 3. 将这些“上月值”合并回原有的日线 df
    # 删掉月度表里原本的当月值列（由日数据聚合得到的），避免重名冲突
    monthly_df = monthly_df[['ts_code', 'year_month', 'month_ret', 'month_mv', 'month_pb']]
    df = pd.merge(df[['ts_code', 'trade_date', 'pct_chg', 'year_month']], monthly_df, on=['ts_code', 'year_month'], how='left')
    df.dropna(subset=['month_ret', 'month_mv', 'month_pb'], inplace=True)
    ## 只保留需要更新的列，防止后续在月内写入重复的列
    df = df[df['trade_date'].isin(dates_to_download)]

    # 【2026-11 修复】行情可能还没更新到"今天"（比如晚上跑，Tushare 当天数据尚未入库），
    # 此时过滤后 df 为空，后面 dropna 会因为取不到列名而抛 KeyError。
    if df.empty:
        print('⚠️ 没有可算的行情数据（stock_bar 可能还没更新到今天），跳过定价因子计算')
        return
    # 5.按交易日分组，并行计算每个交易日的定价因子
    daily_groups = list(df.groupby('trade_date'))
    
    results = Parallel(n_jobs=-1)(
        delayed(calc_single_pricing_factors)(trade_date, day_df) 
        for trade_date, day_df in tqdm(daily_groups, desc='计算定价因子')
    )
    
    # 过滤掉None结果
    pricing_factors = [dic for dic in results if dic is not None]
        
    # 输出结果
    result_df = pd.DataFrame(pricing_factors)
    if result_df.empty:
        print('⚠️ 本次没有生成任何定价因子，跳过写入')
        return
    result_df = result_df.dropna(subset=['MKT', 'SMB', 'HML', 'UMD'])  # 过滤掉因子值为NaN的行
    # 将结果写入数据库
    db_utils.write_to_db(result_df, 'pricing_factors', save_mode='append')
    return 

def calc_single_beta(ts_code, stock_df):
    """
    【2026-11 修订】计算单只股票的 beta 历史，严禁使用未来数据。

    原实现用"全历史"做一次回归 —— 2020 年的 beta 里包含了 2026 年的信息，
    这是典型的前视偏差，会让残差（进而让特质波动率）被未来污染。

    新实现：
      - 每个重估点 i 只用 [i-window, i) 区间（左闭右开，不含当日）的数据
      - 历史不足 window 时用"扩展窗口"（仍然只用过去数据，不用未来）
      - 每隔 BETA_REFIT_EVERY 个交易日重估一次，写成 (ts_code, as_of) 的时间序列

    Returns:
        list[dict]，每条含 as_of（该 beta 从哪天开始生效）与各因子暴露
    """
    try:
        stock_df = stock_df.sort_values('trade_date').reset_index(drop=True)
        n = len(stock_df)
        if n < BETA_MIN_OBS:
            return []

        cols = ['MKT', 'SMB', 'HML', 'UMD']
        recs = []
        for i in range(BETA_MIN_OBS, n, BETA_REFIT_EVERY):
            lo = 0 if i < BETA_WINDOW else i - BETA_WINDOW  # 不足窗口则扩展窗口
            hist = stock_df.iloc[lo:i]                      # 关键：不含第 i 天
            if len(hist) < BETA_MIN_OBS:
                continue
            X = np.column_stack([np.ones(len(hist)), hist[cols].to_numpy(dtype=float)])
            y = hist['pct_chg'].to_numpy(dtype=float)
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            recs.append({
                'ts_code': ts_code,
                'as_of': int(stock_df['trade_date'].iloc[i]),
                'intercept': float(beta[0]),
                'MKT_beta': float(beta[1]),
                'SMB_beta': float(beta[2]),
                'HML_beta': float(beta[3]),
                'UMD_beta': float(beta[4]),
            })
        return recs

    except Exception as e:
        # 保持并行任务不中断，但输出最小必要信息便于排查
        print(f"calc_single_beta 失败: ts_code={ts_code}, error={type(e).__name__}: {e}")
        return []


def calc_single_resid(code, stock_df, beta_hist):
    """
    【2026-11 修订】按 as_of 做"向后对齐"的 beta 匹配，再用当日 beta 算残差。

    即：第 t 天只能用 as_of <= t 的、最近一次重估出来的 beta。
    """
    try:
        if beta_hist is None or len(beta_hist) == 0:
            return pd.DataFrame()

        df = stock_df.sort_values('trade_date').reset_index(drop=True).copy()

        # 【2026-11 修复】库里 stock_bar.trade_date 是"字符串"(VARCHAR)，
        # 而 as_of 是整数，merge_asof 要求两侧同类型，否则报
        # "Incompatible merge dtype ... both sides must have numeric dtype"。
        # 这里统一转成 int64 再合并，合并完把临时列删掉。
        df['_td'] = pd.to_numeric(df['trade_date'], errors='coerce')
        df = df.dropna(subset=['_td'])
        if df.empty:
            return pd.DataFrame()
        df['_td'] = df['_td'].astype('int64')

        bh = beta_hist.copy()
        bh['_asof'] = pd.to_numeric(bh['as_of'], errors='coerce')
        bh = bh.dropna(subset=['_asof'])
        if bh.empty:
            return pd.DataFrame()
        bh['_asof'] = bh['_asof'].astype('int64')
        bh = bh.sort_values('_asof')[['_asof', 'intercept', 'MKT_beta', 'SMB_beta', 'HML_beta', 'UMD_beta']]

        # merge_asof：为每个交易日找"不晚于该日"的最近一条 beta
        merged = pd.merge_asof(df, bh, left_on='_td', right_on='_asof', direction='backward')
        merged = merged.dropna(subset=['MKT_beta'])
        if merged.empty:
            return pd.DataFrame()

        X = np.column_stack([
            np.ones(len(merged)),
            merged[['MKT', 'SMB', 'HML', 'UMD']].to_numpy(dtype=float),
        ])
        beta_mat = merged[['intercept', 'MKT_beta', 'SMB_beta', 'HML_beta', 'UMD_beta']].to_numpy(dtype=float)
        y = merged['pct_chg'].to_numpy(dtype=float)
        merged['resid'] = y - np.einsum('ij,ij->i', X, beta_mat)
        return merged[['ts_code', 'trade_date', 'resid']]  # _td / _asof 不参与输出
    except Exception as e:
        print(f"calc_single_resid 失败: ts_code={code}, error={type(e).__name__}: {e}")
        return pd.DataFrame()

def calc_resid():
    """
    需要能够判断是否需要获取beta，没有就计算
    计算resid后，直接写入数据库
    支持append新数据
    """
    compute_pricing_factors()
    dates_to_download = get_data.get_dates_todo('stock_resids')
    if not dates_to_download:
        print("残差数据已是最新")
        return

    # 把定价因子和股票日线数据合并在一起，减少后续计算时的重复读取和合并 
    query = f"""
    SELECT b.ts_code, b.trade_date, b.pct_chg, p.MKT, p.SMB, p.HML, p.UMD
    FROM stock_bar b
    LEFT JOIN (SELECT trade_date, MKT, SMB, HML, UMD FROM pricing_factors) p
    ON b.trade_date = p.trade_date
    WHERE b.trade_date >= '{dates_to_download[0]}' AND b.trade_date <= '{dates_to_download[-1]}'
    ORDER BY b.trade_date, b.ts_code
    """
    df = db_utils.read_sql(query)
    
    # **过滤掉定价因子为NaN的行**
    df = df.dropna(subset=['pct_chg', 'MKT', 'SMB', 'HML', 'UMD'])
    if df.empty:
        print('没有可用于计算残差的数据')
        return

    # ==================== 2026-11 修订：beta 改为滚动/扩展窗口 ====================
    # 原实现：只在首次运行时算一次全样本 beta，之后永久复用（count > 5000 就跳过）。
    # 问题：1) 首次计算用了全历史 → 前视偏差；2) 之后永不更新 → 新旧数据口径不一致。
    # 现在：每次都按因果窗口重算完整 beta 历史（约几分钟），保证全样本口径一致。
    # 是否真的需要重算 beta：
    #   - 表不存在 → 必须算
    #   - BETA_FULL_REBUILD=True → 强制算
    #   - 已有 beta 太旧（超过 BETA_MAX_AGE_DAYS 天）→ 重算
    #   - 否则复用（日常增量更新时省下 20-40 分钟）
    need_beta = True
    try:
        if (not BETA_FULL_REBUILD) and db_utils.table_exists('stock_betas'):
            _last = db_utils.read_sql("SELECT MAX(as_of) AS m FROM stock_betas").iloc[0, 0]
            if _last is not None:
                _gap = (pd.to_datetime(str(int(dates_to_download[-1])), format='%Y%m%d')
                        - pd.to_datetime(str(int(_last)), format='%Y%m%d')).days
                need_beta = _gap > BETA_MAX_AGE_DAYS
                if not need_beta:
                    print(f'复用已有 beta（最新 as_of={_last}，距今 {_gap} 天），跳过重算')
    except Exception as _e:
        print(f'beta 状态检查失败，将重算：{_e}')

    if need_beta:
        print('开始重算滚动 beta（只用历史数据，不含未来）...')
        # beta 需要更长的历史，这里单独取全量数据（不受 dates_to_download 限制）
        beta_src = db_utils.read_sql("""
            SELECT b.ts_code, b.trade_date, b.pct_chg, p.MKT, p.SMB, p.HML, p.UMD
            FROM stock_bar b
            INNER JOIN pricing_factors p ON b.trade_date = p.trade_date
            WHERE p.MKT IS NOT NULL
            ORDER BY b.ts_code, b.trade_date
        """)
        beta_src = beta_src.dropna(subset=['pct_chg', 'MKT', 'SMB', 'HML', 'UMD'])

        beta_lists = Parallel(n_jobs=-1)(
            delayed(calc_single_beta)(code, g) for code, g in beta_src.groupby('ts_code')
        )
        beta_recs = [r for lst in beta_lists for r in lst]
        if not beta_recs:
            print('未生成可用 beta：样本可能不足（当前阈值 >= %d）或数据异常' % BETA_MIN_OBS)
            return
        beta_df = pd.DataFrame(beta_recs)
        db_utils.write_to_db(beta_df, 'stock_betas', save_mode='replace')
        print(f'beta 历史已更新：{len(beta_df):,} 条（{beta_df.ts_code.nunique()} 只股票）')

    else:
        beta_df = db_utils.read_sql(
            "SELECT ts_code, as_of, intercept, MKT_beta, SMB_beta, HML_beta, UMD_beta FROM stock_betas")

    # 按股票拆成字典，逐股做 merge_asof（按 as_of 向后对齐，绝不使用未来 beta）
    beta_by_code = {c: g for c, g in beta_df.groupby('ts_code')}
    groups = df.groupby('ts_code')

    resid_results = Parallel(n_jobs=-1)(
        delayed(calc_single_resid)(code, group_df, beta_by_code.get(code))
        for code, group_df in tqdm(groups, desc='计算残差')
    )
    resid_results = [x for x in resid_results if x is not None and not x.empty]
    if not resid_results:
        print('未生成可用残差：请检查beta表或有效样本区间')
        return
    # 合并结果
    all_resid = pd.concat(resid_results, ignore_index=True)
    # upsert：重跑不会产生重复行
    db_utils.write_to_db(all_resid, 'stock_resids', save_mode='upsert',
                         dedup_keys=['ts_code', 'trade_date'])

def calc_spec_vol():
    """
    基于 stock_resids 计算特质波动率因子（日频）
    特质波动率 = 近20个交易日残差的波动率 = std(residuals)
    结果存入 spec_vol 表，列为 (ts_code, trade_date, factor)
    """
    dates_to_download = get_data.get_dates_todo('spec_vol')
    if not dates_to_download:
        print("特质波动率因子数据已是最新")
        return

    # 往前多取 45 自然日作为缓冲，确保能填满 20 交易日滚动窗口
    start_dt = pd.to_datetime(str(dates_to_download[0]), format='%Y%m%d') - timedelta(days=45)
    start_str = start_dt.strftime('%Y%m%d')

    query = f"""
    SELECT ts_code, trade_date, resid
    FROM stock_resids
    WHERE trade_date >= '{start_str}' AND trade_date <= '{dates_to_download[-1]}'
    ORDER BY ts_code, trade_date
    """
    try:
        df = db_utils.read_sql(query)
    except Exception as e:
        print(f"⚠️ 读取 stock_resids 失败（可能尚未生成，请先运行 calc_resid）：{e}")
        return

    if df.empty:
        print("stock_resids 为空，请先运行 calc_resid()")
        return

    df['trade_date'] = df['trade_date'].astype(str)
    df = df.sort_values(['ts_code', 'trade_date'])

    # 按股票分组，计算滚动 20 日波动率
    df['factor'] = df.groupby('ts_code')['resid'].transform(
        lambda x: x.rolling(window=20, min_periods=20).std()
    )

    result = df[df['trade_date'].isin(dates_to_download)][['ts_code', 'trade_date', 'factor']]
    result = result.dropna(subset=['factor'])

    if result.empty:
        print("没有可保存的特质波动率数据（残差历史可能不足 20 个交易日）")
        return

    # upsert：重跑不会产生重复行
    db_utils.write_to_db(result, 'spec_vol', save_mode='upsert',
                         dedup_keys=['ts_code', 'trade_date'])
    print(f"特质波动率因子计算完成，共 {len(result)} 条记录")
def winsorize(series, n=3):
    """按 n 倍标准差缩尾，将超过范围的值替换为边界值"""
    mean, std = series.mean(), series.std()
    return series.clip(mean - n * std, mean + n * std)


def rebuild_all():
    """
    【2026-11 新增】全量重建因子链。

    为什么不直接调 calc_resid()：
        calc_resid / calc_spec_vol 都是"增量"逻辑 —— 库里已经是最新就直接 return。
        但改了算法（比如 beta 从全样本换成滚动窗口）时，旧数据是错的，
        必须先把派生表清掉，才会重算历史。

    顺序：清空派生表 → 定价因子 → beta/残差 → 特质波动率
    """
    from quant_infra.db_utils import init_db

    print('=' * 50)
    print('全量重建：将清空 pricing_factors / stock_betas / stock_resids / spec_vol')
    print('=' * 50)

    conn = init_db()
    for t in ['pricing_factors', 'stock_betas', 'stock_resids', 'spec_vol']:
        conn.execute(f'DROP TABLE IF EXISTS {t}')
        print(f'  已清空 {t}')
    conn.close()

    print('\n>>> 第 1/3 步：重算定价因子')
    compute_pricing_factors()

    print('\n>>> 第 2/3 步：重算滚动 beta 与残差')
    calc_resid()

    print('\n>>> 第 3/3 步：重算特质波动率')
    calc_spec_vol()

    print('\n✅ 全量重建完成')
