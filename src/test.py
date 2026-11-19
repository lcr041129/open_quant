# -*- coding: utf-8 -*-
"""
我的量化操作台 —— 所有操作都在这个文件里完成。

用法：改下面的 TASK，然后运行
    python src/test.py

可选 TASK：
    'check'     查数据（只看，不动库）
    'download'  下载/增量更新行情 + 每日指标
    'refresh'   增量重算因子（有新数据时用，很快）
    'rebuild'   全量重建因子链（清空后重算，改了算法时用，20–40 分钟）
    'eval'      评估因子，出 summary.csv 和净值图
    'trade'     模拟实盘（买前 N 只，含交易成本）
    'daily'     一条龙：download → refresh → eval
"""

# ============ 每次只改这里 ============
TASK = 'eval'
FACTOR = 'spec_vol_positive'     # 要评估的因子表名
SAMPLE = '全市场'                 # '全市场' / '中证800' / '中证1000'
N_TOP = 5                        # 模拟交易买几只
# =====================================


def task_check():
    from quant_infra.db_utils import read_sql
    print(read_sql("SELECT * FROM stock_bar LIMIT 10").to_string())


def task_download():
    from quant_infra.get_data import get_stock_data_by_date, get_daily_basic
    print('>>> 更新日线行情')
    get_stock_data_by_date()
    print('>>> 更新每日指标')
    get_daily_basic()


def _rebuild_positive_table():
    """把 spec_vol 取反存成 spec_vol_positive（低波异象是越小越好，反过来才好把低波当多头）"""
    from quant_infra.db_utils import init_db
    conn = init_db()
    try:
        n = conn.execute("SELECT COUNT(*) FROM spec_vol").fetchone()[0]
    except Exception as e:
        print(f'⚠️ spec_vol 不存在，跳过反向表重建（先跑 rebuild）：{e}')
        conn.close()
        return
    conn.execute("CREATE OR REPLACE TABLE spec_vol_positive AS "
                 "SELECT ts_code, trade_date, -factor AS factor FROM spec_vol")
    conn.close()
    print(f'>>> spec_vol_positive 已重建（{n:,} 行）')


def task_refresh():
    """增量：只算新日期的因子，库里已是最新就秒退"""
    from quant_infra.factor_calc import calc_resid, calc_spec_vol
    print('>>> 增量重算：定价因子 / 残差')
    calc_resid()
    print('>>> 增量重算：特质波动率')
    calc_spec_vol()
    _rebuild_positive_table()


def task_rebuild():
    """全量：清空派生表后从头重算（改了因子算法才需要）"""
    from quant_infra.factor_calc import rebuild_all
    rebuild_all()
    _rebuild_positive_table()


def task_eval():
    from quant_infra.factor_analyze import evaluate_factor, group_plot

    print(f'>>> 评估因子 {FACTOR}（样本={SAMPLE}）')
    evaluate_factor(factor_table=FACTOR, fac_freq='日度', samples=SAMPLE)
    for freq in ['日度', '周度', '月度']:
        try:
            group_plot(sample=SAMPLE, freq=freq, line='ls_ret', factor_table=FACTOR)
        except Exception as e:
            print(f'  [{freq}] 画图跳过：{e}')
    print(f'>>> 结果在 factor_mining/{FACTOR}/output/')


def task_trade():
    from quant_infra.trade import simulate_trade

    simulate_trade(factor_table=FACTOR, trade_freq='月度', n_top=N_TOP,
                   sample=SAMPLE, is_ascending=False)


TASKS = {
    'check': task_check,
    'download': task_download,
    'refresh': task_refresh,
    'rebuild': task_rebuild,
    'eval': task_eval,
    'trade': task_trade,
}

if __name__ == '__main__':
    if TASK == 'daily':
        task_download()
        task_refresh()
        task_eval()
    else:
        if TASK not in TASKS:
            raise ValueError(f'未知 TASK: {TASK}，可选 {list(TASKS) + ["daily"]}')
        TASKS[TASK]()

    print('\n✅ 完成')
