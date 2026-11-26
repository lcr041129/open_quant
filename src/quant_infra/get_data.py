import tushare as ts
import duckdb
import pandas as pd
import numpy as np
import time
import math
from datetime import datetime, timedelta
from tqdm import tqdm

from joblib import Parallel, delayed
import os
import threading
from quant_infra import db_utils
from quant_infra.const import *
from pathlib import Path


# Tushare配置，请确保在环境变量中设置了TS_TOKEN（相关流程请自行ai，或在此处直接输入token）。
token = os.getenv('TS_TOKEN')

# ---- 全局限流器：所有线程共用一个时间戳，保证两次请求之间有最小间隔 ----
_api_lock = threading.Lock()
_last_call_ts = [0.0]


def _throttle():
    """线程安全的请求节流，替代原来每个 worker 各自 sleep 的做法"""
    with _api_lock:
        wait = API_MIN_INTERVAL - (time.time() - _last_call_ts[0])
        if wait > 0:
            time.sleep(wait)
        _last_call_ts[0] = time.time()


def _get_pro_client():
    if not token:
        raise RuntimeError('未找到TS_TOKEN环境变量，请先配置后再运行。')
    # 显式传入 token，避免 tushare 在导入阶段进行 token 连接
    return ts.pro_api(token)

# ====================  数据获取函数  ====================
def get_ins_history(index_code, start_date='20160101', end_date=None, force=False):
    """
    【2026-11 新增】拉取指数的**历史成分股**（point-in-time），按月采样。

    为什么需要：`get_ins()` 只能拿到"最近一个月"的成分股，用它去回溯 2016 年，
    等于用今天的成分股做历史回测 —— 这叫幸存者偏差，会让结果偏乐观。

    返回：
        DataFrame[trade_date, con_code]，每个月的成分股快照（trade_date 为该月采样日）
        若拉取失败（无权限/网络问题）返回 None，调用方应退回旧行为并打印警告
    """
    path = Path(BASIC_INFO_PATH) / f'{index_code}_ins_history.csv'
    if path.exists() and not force:
        try:
            df = pd.read_csv(path, dtype={'trade_date': str, 'con_code': str})
            if not df.empty:
                return df
        except Exception:
            pass

    pro = _get_pro_client()
    end_date = end_date or datetime.now().strftime('%Y%m%d')
    months = pd.period_range(
        pd.to_datetime(start_date, format='%Y%m%d'),
        pd.to_datetime(end_date, format='%Y%m%d'), freq='M')

    frames, fail = [], 0
    for m in tqdm(months, desc=f'拉取 {index_code} 历史成分股'):
        try:
            _throttle()
            tmp = pro.index_weight(index_code=index_code, trade_date=m.strftime('%Y%m'))
            if tmp is not None and not tmp.empty:
                snap = tmp[['trade_date', 'con_code']].copy()
                snap['snapshot_month'] = m.strftime('%Y%m')
                frames.append(snap)
            fail = 0
        except Exception as e:
            fail += 1
            if fail >= 3:      # 连续失败说明没有权限，直接放弃，不要卡住整条流水线
                print(f'⚠️ 拉取历史成分股失败（可能是积分权限不足）：{e}')
                return None

    if not frames:
        return None

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=['snapshot_month', 'con_code'])
    Path(BASIC_INFO_PATH).mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f'{index_code} 历史成分股已保存：{len(df)} 行 → {path}')
    return df


def get_pit_members(index_code, start_date='20160101', end_date=None):
    """
    【2026-11 新增】把历史成分股快照展开成"每月一份、缺失月份用上个月顺延"的名单。
    返回 DataFrame[ym, ts_code]（ym 形如 '201601'），可直接用于按日期过滤样本。
    拿不到历史数据时返回 None（调用方应退回旧口径并给出警告）。
    """
    hist = get_ins_history(index_code, start_date=start_date, end_date=end_date)
    if hist is None or hist.empty:
        return None

    hist = hist.copy()
    hist['ym'] = hist['snapshot_month'].astype(str).str[:6]
    snap = {ym: set(g['con_code'].astype(str)) for ym, g in hist.groupby('ym')}

    months = sorted(snap.keys())
    full_months = pd.period_range(
        pd.Period(months[0] + '01', freq='M'),
        pd.Period(months[-1] + '01', freq='M'), freq='M'
    ).strftime('%Y%m').tolist()

    filled, last = {}, None
    for ym in full_months:
        last = snap.get(ym, last)      # 该月无快照则沿用上月名单
        filled[ym] = last or set()

    rows = [(ym, code) for ym, codes in filled.items() for code in codes]
    return pd.DataFrame(rows, columns=['ym', 'ts_code'])


def get_ins(index_code):
    """获取指数成分股并保存，tushare接口只能获取最近一个月的成分股数据，所以这里自动计算上个月的日期范围"""
    today = datetime.now()
    # 这个月的第一天减去一天，就是上个月的最后一天
    last_day_of_last_month = today.replace(day=1) - timedelta(days=1)
    first_day_of_last_month = last_day_of_last_month.replace(day=1)
    
    start = first_day_of_last_month.strftime('%Y%m%d')
    end = last_day_of_last_month.strftime('%Y%m%d')
    
    try:
        pro = _get_pro_client()
        ins = pro.index_weight(index_code=index_code, start_date=start, end_date=end)
        if ins is None or ins.empty:
            print(f"警告: 未获取到指数 {index_code} 的成分股数据")
            return set()
        
    ## 一些内存较小的表，用csv存储
        Path(BASIC_INFO_PATH).mkdir(parents=True, exist_ok=True)
        ins['con_code'].drop_duplicates().to_csv(f'{BASIC_INFO_PATH}/{index_code}_ins.csv', index=False)

        ins_codes = ins['con_code'].unique().tolist()
        return set(ins_codes)
    except Exception as e:
        # 使用 from e 可以保留原始的错误轨迹 (Traceback)
        raise RuntimeError(f"获取指数成分股失败") from e

def get_trade(start_date, end_date):
    """获取交易日历"""
    pro = _get_pro_client()
    df = pro.trade_cal(exchange='SSE', is_open='1', start_date=start_date, end_date=end_date, fields='cal_date')
    # 【2026-11-20 修复1】接口可能因网络/代理异常返回空表。
    # 空结果绝不能覆盖本地已有的交易日历，否则整个数据管道会因 KeyError 崩溃。
    if df is None or df.empty or 'cal_date' not in df.columns:
        raise RuntimeError(
            f'交易日历获取失败（返回 {0 if df is None else len(df)} 行）：'
            f'{start_date}~{end_date}，本地 trade_day.csv 未被覆盖。'
        )
        # 【2026-11-20 修复2】与本地已有日历合并，而不是覆盖。
    # 否则"只补最近一段"会把历史日历整段抹掉（数据截断）。
    csv_path = Path(f'{BASIC_INFO_PATH}/trade_day.csv')
    new_cal = df['cal_date'].astype(str)     # 统一成字符串，避免 int/str 混合导致排序失败
    if csv_path.exists():
        try:
            old = pd.read_csv(csv_path, dtype={'cal_date': str})   # 显式指定为字符串
            if 'cal_date' in old.columns:
                new_cal = (pd.concat([old['cal_date'].astype(str), new_cal], ignore_index=True)
                             .drop_duplicates()
                             .sort_values()
                             .reset_index(drop=True))
        except Exception as e:
            print(f'[警告] 读取旧交易日历失败，将用新数据重建：{e}')   # 不静默
    df = pd.DataFrame({'cal_date': new_cal})
    df.to_csv(csv_path, index=False)
    return df

def fetch_bar_by_single_date(date):  ## 增加重试机制，避免偶尔的网络问题导致数据缺失
    for i in range(4):  # 最多重试4次
        try:
            pro = _get_pro_client()
            _throttle()
            df = pro.daily(trade_date=date)
            if df is not None:
                # 【2026-11 修订】不再删除 |pct_chg| >= 35% 的行。
                # 原因：新股首日（主板 +44%）、科创板/创业板首日不限涨跌幅、北交所 ±30%，
                # 这些都是合法行情；删行会让"高波动股票"的极端日凭空消失，
                # 而 spec_vol 研究的就是波动率，等于把因子原料削掉一块。
                # 这里只做标记，异常值交给下游按截面缩尾处理。
                df = df.copy()
                df['is_extreme'] = df['pct_chg'].abs() >= 35
                time.sleep(0.2)
                return df
        except Exception as e:
            if "最多访问" in str(e): # 如果是频率限制，多睡一会儿.睡满一分钟后再试（4*15秒）
                time.sleep(LIMIT_SLEEP_SECONDS)
            else:
                print(f"日期 {date} 第 {i+1} 次尝试失败: {e}") #网络问题，再试一次
                time.sleep(2)
    return None
def fetch_basic_by_single_date(date):  ## 增加重试机制，避免偶尔的网络问题导致数据缺失
    for i in range(4):  # 最多重试4次
        try:
            pro = _get_pro_client()
            _throttle()
            df = pro.daily_basic(trade_date=date)
            if df is not None:
                time.sleep(0.3)
                return df
        except Exception as e:
            if "最多访问" in str(e): # 如果是频率限制，多睡一会儿.睡满一分钟后再试（4*15秒）
                time.sleep(LIMIT_SLEEP_SECONDS)
            else:
                print(f"日期 {date} 第 {i+1} 次尝试失败: {e}") #网络问题，再试一次
                time.sleep(2)
    return None
def get_data_by_date(single_function, table_name):
    """
    按交易日多线程循环获取股票日频数据，自动保存数据，返回为空
    
    Args:
        single_function: 下载单日数据的函数
        table_name: DuckDB表名
    """    
    # 过滤出需要下载的日期
    dates_to_download = get_dates_todo(table_name)
    
    if not dates_to_download:
        print("数据已是最新")
        return 

    print(f"正在下载从{(dates_to_download)[0]}到{(dates_to_download)[-1]}的数据")

    # 【2026-11 修订】下载是 I/O 密集型，用线程即可（进程会额外 pickle 大量 DataFrame）；
    # 并发数受 DATA_N_JOBS 限制，且每次请求都过 _throttle()，避免被 Tushare 限流。
    results = Parallel(n_jobs=DATA_N_JOBS, prefer="threads")(
        delayed(single_function)(date) for date in tqdm(dates_to_download, desc="下载进度"))

    # 筛选出非空的数据
    all_df_list = [df for df in results if df is not None and not df.empty]

    if all_df_list:
        new_data = pd.concat(all_df_list, ignore_index=True)
        new_data.sort_values(by=['trade_date', 'ts_code'], ascending=False, inplace=True)
        # 【2026-11 修订】upsert：重跑同一段日期不会产生重复行
        db_utils.write_to_db(new_data, table_name, save_mode='upsert',
                             dedup_keys=['ts_code', 'trade_date'])
def get_stock_data_by_date():
    """获取股票日频数据"""
    get_data_by_date(fetch_bar_by_single_date, table_name='stock_bar')

def get_daily_basic():
    """获取每日指标，如换手率、量比、PB、PE、PS、股息率、总股本、总市值"""
    get_data_by_date(fetch_basic_by_single_date, table_name='daily_basic')

def get_index_data(index_code):
    """获取指数日频数据"""
    # 首先尝试从本地 DuckDB 中读取，避免每次运行都向 Tushare 发起网络请求并重复写入
    #获取下载日期范围
    dates_to_download = get_dates_todo('index_data', ts_code=index_code)
    if not dates_to_download:
        return db_utils.read_sql(f"SELECT * FROM index_data WHERE ts_code='{index_code}'")
    
    else:
        pro = _get_pro_client()
        df = pro.index_daily(ts_code=index_code, start_date=dates_to_download[0], end_date=dates_to_download[-1])
        if df is not None and not df.empty:
            db_utils.write_to_db(df, 'index_data', save_mode='append')
        index_df = db_utils.read_sql(f"SELECT * FROM index_data WHERE ts_code='{index_code}'")
        return index_df

def get_dates_todo(table_name,ts_code=None,start_date= START_DATE):
    """
    获取需要下载更新数据的时间范围
    str: max_trade_day 为数据库中已有数据的最大交易日
    str: latest_day 为当前最新的交易日（根据当前时间自动计算）
    str: table_max_day 为数据库表中已有数据的最大日期记录
    trade_days 为交易日历
    Args:
        table_name: 数据库表名
        ts_code: 股票代码（可选）

    Returns:
        dates_to_download: 需要更新的日期列表，若无须更新则返回None
    """
    now = datetime.now()
    
    # 匹配tushare数据入库时间：大于等于18点算当日，否则停在昨天
    if now.hour >= 18:
        latest_date = now.date()
    else:
        latest_date = now.date() - timedelta(days=1)
        
    # 若为周末，调整至周五
    if latest_date.weekday() >= 5:
        latest_date -= timedelta(days=latest_date.weekday() - 4) #周六的weekday()是5，周日是6，调整到周五就是减去1或2天
        
    latest_day = latest_date.strftime('%Y%m%d')

    trade_day_path = Path(f'{BASIC_INFO_PATH}/trade_day.csv')
    trade_day_path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在
    # 初始化读取交易日历并比较
    # 【2026-11-20 修复】本地日历可能为空/损坏（例如曾被空返回覆盖），
    # 此时视为"无日历"，走重新下载，而不是让整个流程崩在 KeyError。
    trade_days = pd.DataFrame()
    if trade_day_path.exists():
        try:
            trade_days = pd.read_csv(trade_day_path)
        except Exception:
            trade_days = pd.DataFrame()
    if not trade_days.empty and 'cal_date' in trade_days.columns:
        max_trade_day = trade_days['cal_date'].astype(str).max()
    else:
        max_trade_day = '0'
        
    # 当前最新日期latest_day 超出日历已有最大日期max_trade_day，调用get_trade更新max_trade_day
    if latest_day > max_trade_day:
        trade_days = get_trade(start_date, latest_day)
        max_trade_day = trade_days['cal_date'].astype(str).max()
        
    # 获取数据表中最新的日期记录
    try:
        if ts_code is not None:
            query = f"SELECT MAX(trade_date) as max_date FROM {table_name} WHERE ts_code='{ts_code}'"
        else:
            query = f"SELECT MAX(trade_date) as max_date FROM {table_name}"
        result = db_utils.read_sql(query)
        table_max_day = str(result.iloc[0, 0])
    except RuntimeError:
        # db_utils 已将锁定/占用等严重错误包装为 RuntimeError，直接向上抛出
        raise
    except duckdb.CatalogException:
        # 【2026-11-26 修复】只有「表不存在」才是首次运行的正常情况。
        # 原来写的是 except Exception，把「列名写错」（BinderException）这类编码错误
        # 也一起吞了：stock_betas 的日期列叫 as_of 而不叫 trade_date，
        # 查 MAX(trade_date) 会报 BinderException，却被当成「表是空的」，
        # 静默返回全部 2915 个交易日（2016-01-04 ~ 2027-12-31）。
        # 现在只吞 CatalogException，其它错误立刻暴露。
        table_max_day = '0'
    
    # 若表数据落后于最新交易日，则需要返回需要更新的日期列表，下载最新交易数据
    if table_max_day < max_trade_day:
        dates_to_download_df =trade_days[trade_days['cal_date'].astype(str) > table_max_day]
        dates_to_download = dates_to_download_df['cal_date'].astype(str).tolist()
        return sorted(dates_to_download)

def get_basic():
    """获取股票基本信息，本地有数据且未超过一年则直接返回，否则从 tushare 重新拉取"""
    last_fetch = get_last_fetch_date('stock_basic')
    if last_fetch:
        last_fetch_dt = datetime.strptime(last_fetch, '%Y%m%d')
        if datetime.now() - last_fetch_dt < timedelta(days=BASIC_RENEW_DAYS):
            return db_utils.read_sql('SELECT * FROM stock_basic')
    pro = _get_pro_client()
    df = pro.stock_basic()
    db_utils.write_to_db(df, 'stock_basic', save_mode='replace')
    set_last_fetch_date('stock_basic')
    return df

def fetch_finan_by_single_stock(ts_code):
    for i in range(4):  # 最多重试4次
        try:
            pro = _get_pro_client()
            df = pro.fina_indicator(ts_code=ts_code)
            if df is not None:
                time.sleep(0.8)  # 财务接口频率限制较严，适当放慢
                return df
        except Exception as e:
            if '最多访问' in str(e):
                time.sleep(LIMIT_SLEEP_SECONDS)
                # 四次尝试,每个核心睡满一分钟
            else:
                print(f"{ts_code} 第 {i+1} 次尝试失败: {e}")
                time.sleep(1)
    return None
def get_last_fetch_date(table_name):
    """从 fetch_log.csv 读取指定表的上次抓取日期，不存在返回 None"""
    if not os.path.exists(FETCH_LOG_PATH):
        return None
    df = pd.read_csv(FETCH_LOG_PATH, dtype=str)
    row = df[df['table_name'] == table_name]
    if row.empty:
        return None
    return row.iloc[0]['last_fetch_date']

def set_last_fetch_date(table_name):
    """将指定表的抓取日期更新为今天，写入 fetch_log.csv"""
    today = datetime.now().strftime('%Y%m%d')
    if os.path.exists(FETCH_LOG_PATH):
        df = pd.read_csv(FETCH_LOG_PATH, dtype=str)
        df = df[df['table_name'] != table_name] # 删除已有的行,保留别的表的更新时间
    else:
        df = pd.DataFrame(columns=['table_name', 'last_fetch_date'])
    new_row = pd.DataFrame({'table_name': [table_name], 'last_fetch_date': [today]})
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(FETCH_LOG_PATH, index=False)

def get_financial():
    """获取全量财务数据，每6个月更新一次。从 stock_basic 读取股票列表，并行按股票抓取后统一写库。
    因为tushare的限制,导致下载的时间很久,大约30分钟
    """
    last_fetch = get_last_fetch_date('fina_indicator')
    if last_fetch:
        last_fetch_dt = datetime.strptime(last_fetch, '%Y%m%d')
        if datetime.now() - last_fetch_dt < timedelta(days=FINANCIAL_RENEW_DAYS):
            print(f"财务数据无需更新，上次更新于 {last_fetch}")
            return

    stocks_df = get_basic()
    ts_codes = stocks_df['ts_code'].tolist()
    print(f"开始下载 {len(ts_codes)} 只股票的财务数据...")

    results = Parallel(n_jobs=-1)(
        delayed(fetch_finan_by_single_stock)(code) for code in tqdm(ts_codes, desc="下载进度"))

    all_df = [df for df in results if df is not None and not df.empty]
    if all_df:
        new_data = pd.concat(all_df, ignore_index=True)
        db_utils.write_to_db(new_data, 'fina_indicator', save_mode='replace')
        set_last_fetch_date('fina_indicator')
def get_industry():
    last_fetch = get_last_fetch_date('sw_industry')
    if last_fetch:
        last_fetch_dt = datetime.strptime(last_fetch, '%Y%m%d')
        if datetime.now() - last_fetch_dt < timedelta(days=INDUSTRY_RENEW_DAYS):
            return db_utils.read_sql('SELECT * FROM sw_industry')
    # 本地没有或已经超过指定天数，则从 tushare 获取
    all_data = []
    limit = 3000  # 设置单次获取上限
    offset = 0    # 初始偏移量为0
    pro = _get_pro_client()
    while True:
        # 传入分页参数
        df = pro.index_member_all(limit=limit, offset=offset)
        # 如果返回的 DataFrame 为空，说明已经取到了最后
        if df.empty:
            print("已获取所有数据。")
            break
            
        all_data.append(df)
        print(f"已获取偏移量 {offset} 开始的 {len(df)} 条数据")
        # 增加偏移量，准备取下一页
        offset += limit
        
    # 合并所有数据
    df = pd.concat(all_data, ignore_index=True)
    db_utils.write_to_db(df, 'sw_industry', save_mode='replace')
    set_last_fetch_date('sw_industry')
    return df

# if __name__ == "__main__":
    # pro = _get_pro_client()
    # df = pro.index_member_all()
    # df.to_csv("test.csv")


