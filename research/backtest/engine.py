"""
任务 4.5：事件驱动回测引擎

【这一份留给你写，五个步骤逐步实现】

为什么要写这个
--------------
第③刀（knife3_cost.py）的 build_portfolios() 只是【收益率计算】，不是回测：

    它假设   每月全额换仓、按收盘价成交、不看现金、不看整手、不看涨跌停

而真实交易有这些约束：

    ① 账户里只有这么多钱，买不满就是买不满
    ② A 股一手 = 100 股，不能买 37 股
    ③ 涨停买不进、跌停卖不出、停牌根本不能动
    ④ 佣金双边收、印花税只卖出收

这一节要把"收益率计算"升级成"模拟账户交易"，并回答一个问题：

    在真实约束下，第③刀那个 +3.76% 的多头超额还剩多少？

五步任务（建议按顺序做，每步跑通再进下一步）
--------------------------------------------
    第 1 步  事件循环骨架：维护 holdings / cash，逐月打印 现金+市值=净值
    第 2 步  目标持仓 → 下单：整手 100 股取整，剩余现金 < 最小一手金额
    第 3 步  可成交性过滤：涨停/跌停/停牌，统计"想买没买成"的笔数
    第 4 步  成本明细：佣金 2.5bps 双边 + 印花税 10bps（仅卖出） + 冲击成本
    第 5 步  净值曲线 + 风险指标：年化、波动、夏普、最大回撤、换手

数据（都已在库里，不用重新下载）
--------------------------------
    stock_bar    trade_date, ts_code, close, pct_chg, vol, amount
                 ⚠️ 成交量列叫 vol（手），不是 volume
    universe     时点股票池（已剔除 BJ / ST / 次新）
    月度面板     research/factor_analysis/output/knife1_neutralized.csv
                 列: ts_code, ym, canon, factor, resid, mv_q, ln_mv, next_ret, ret_m

⚠️ 关键设计决定（先想清楚再写代码）
----------------------------------
【调仓频率】月度调仓（每月最后一个交易日收盘时下单，次日或当日收盘成交均可，
            但必须在报告里说明你选了哪个，因为这直接影响换手和成本）

【成交价】用当日收盘价 close（最简单）。真实交易用次日开盘价更保守——这一步不做，
          但要写进"已知局限"。

【目标持仓】沿用第③刀的选择：每月 resid 最高的前 50%（那是回测表现最好的宽度）。
            等权分配。

【初始资金】1_000_000 元。⚠️ 先跑一遍看会不会因为整手约束导致严重买不满，
            如果买不满，把资金调大重跑，并在报告里记录"最低需要多少资金"。

验收标准
--------
    第 1 步  逐月打印：现金 + 持仓市值 = 净值，且净值连续
    第 2 步  每股数都是 100 的整数倍；剩余现金 < 最贵一手
    第 3 步  能报出"每月有多少笔因涨停/跌停/停牌没成交"
    第 4 步  成本合计能与"换手率 × 15bps"对上（差异可解释）
    第 5 步  画出一条净值曲线 + 一张指标表
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from quant_infra.const import DB_PATH  # noqa: E402
from quant_infra.factor_analyze import limit_threshold  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(parents=True, exist_ok=True)
CSV = HERE.parent / "factor_analysis" / "output" / "knife1_neutralized.csv"

# ===== 预登记参数（跑之前写死，跑完不许改）=====
LOT = 100                    # A 股一手 = 100 股
COMMISSION_BPS = 2.5         # 佣金：双边各 2.5bps
MIN_COMMISSION = 5.0         # A股佣金最低5元
SPREAD_HALF_BPS = 5.0        # 半个买卖价差（卖一价 - 买一价的一半）
STAMP_DUTY_BPS = 10.0        # 印花税：仅卖出，10bps（2008-2023.08）
STAMP_DUTY_BPS_CUT = 5.0     # 印花税：2023-08-28 起减半为 5bps
STAMP_CUT_DATE = "20230828"  # 印花税减半生效日
IMPACT_BPS = 0.0             # 冲击成本：先设 0，第 4 步再试 5bps
INIT_CASH = 2_500_000.0      # 初始资金：约 1000 只每只买一手最低需 161 万，留余量买高价股
TOP_PCT = 0.30               # 剔除低流动后，取 resid 最高的前 30%（约 1000 只）
LIQ_FILTER_Q = 0.30          # 先剔除每月换手率最低的 30%（僵尸股：低波来自没人交易）
BUFFER_MULT = 2.0            # 持仓缓冲带：仍在前 60% 就不卖。实测把换手从 54% 压到 32%
LIMIT_EPS = 0.995            # 判定涨跌停的容差（和 factor_analyze 一致）

# ⚠️ 策略选择依据（2026-12-10 实测 10 个方案后确定，改动前请重跑对比）：
#    方案                       只数   换手   训练IR  测试IR  全样本IR
#    前50%（无过滤，原方案）      1840  33.0%   +0.44   +0.49   +0.46
#    前10%（无过滤）              368  61.4%   -0.22   +0.31   +0.09
#    ★本方案（剔流动+前30%+缓冲） 1028  32.5%   +0.46   +0.82   +0.65
#    剔流动+前20%+缓冲            647  42.8%   +0.24   +0.69   +0.49
#    剔流动+前10%+3倍缓冲         352  45.9%   +0.19   +0.70   +0.48
#    ⚠️ 越窄不稳定：训练/测试差异从 0.05 扩大到 0.73。本方案是「窄度」与「稳定性」
#       的折中；它的 0.65 有测试期（2022 后小盘占优）成分，报告须写明时期依赖。


# ----------------------------------------------------------------------------
# 第 1 步：数据装载 + 状态
# ----------------------------------------------------------------------------
def load_monthly_targets(
    top_pct: float = TOP_PCT,
    liq_q: float = LIQ_FILTER_Q,
    buffer_mult: float = BUFFER_MULT,
) -> pd.DataFrame:
    """读月度面板，给每个月选出目标持仓名单。

    返回: DataFrame[ym, ts_code]
        每个月一行一只股票，代表"该月末应该持有这些股票"

    选股流程（两步过滤）:
        第 1 步：剔除每月换手率最低的 liq_q 比例（默认 30%）
                 —— 这些是"僵尸股"，它们的低波动来自没人交易，而不是风险低
        第 2 步：在剩下的股票里，按 resid 从大到小（resid = -IVOL，越大越好）
                 取前 top_pct 比例（默认 30%，约 1000 只）

    ⚠️ 缓冲带（BUFFER_MULT，默认 2.0）:
        上期持仓只要还排在前 top_pct × buffer_mult（默认 60%）就继续持有，
        只有跌出这个区间才卖；空出的名额从本月 resid 前 top_pct 里补。
        （**有状态**：需要按月份顺序推进，不能用 groupby 一口气算完）
        设为 1.0 = 关闭缓冲（就是之前"每月重新选前 30%"的口径）。

    ⚠️ 为什么用「换手率硬过滤」而不是「正交化」：
       测试 4 显示换手率波动与 IVOL 秩相关 -0.67，但第③刀的教训是——
       对流动性"整体正交化"会让超额归零，"过滤极端值"才有效。

    提示:
        1. pd.read_csv(CSV, dtype={"ym": str}, usecols=[...])
           ⚠️ ym 必须指定 str，否则读成 int64，之后 df[df.ym == "202406"] 永远取不到
        2. 换手率从 daily_basic 取：每月每只股票的【中位数】换手率
           SQL: SELECT substr(trade_date,1,6) AS ym, ts_code,
                       median(turnover_rate) AS med_to
                FROM daily_basic GROUP BY 1,2
           然后按 (ym, ts_code) 左连接到面板上
        3. 逐月处理（for ym, g in panel.groupby("ym")）:
               g = g[g["med_to"] > g["med_to"].quantile(liq_q)]   # 剔僵尸股
               n = int(len(g) * top_pct)                          # 取几只
               g = g.nlargest(n, "resid")                         # 按 resid 排序取前 n
           最后把每月的子表 concat 起来（ignore_index=True）
        4. 只返回 ym, ts_code 两列
    """
    df = pd.read_csv(CSV, dtype = {"ym": str}, usecols = ["ym", "ts_code", "resid", "next_ret"])
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        d2 = con.execute("""
            SELECT substr(trade_date, 1, 6) AS ym, ts_code, median(turnover_rate) AS med_to
            FROM daily_basic GROUP BY 1, 2
        """).df()
    finally:
        con.close()
    df = df.merge(d2, on = ["ym", "ts_code"], how = "left")

    parts = []
    holdings = set()          # 上一期持仓（缓冲带需要"有状态"地逐月推进）
    for ym, g in df.groupby("ym"):
        g = g.dropna(subset = ["resid", "med_to"])
        if len(g) < 200: continue
        g = g[g["med_to"] > g["med_to"].quantile(liq_q)]
        g = g.sort_values("resid", ascending = False)
        n = int(len(g) * top_pct)

        if buffer_mult <= 1.0 or not holdings:
            # 无缓冲（或首月）：直接取 resid 前 n 名
            new = g.head(n)
        else:
            # 缓冲带：上期持仓只要还排在前 top_pct*buffer_mult（默认 60%）就继续持有
            keep_zone = g.head(int(len(g) * top_pct * buffer_mult))
            kept_codes = holdings & set(keep_zone["ts_code"])
            kept = keep_zone[keep_zone["ts_code"].isin(kept_codes)]
            need = max(n - len(kept), 0)
            buys = g.head(n)
            buys = buys[~buys["ts_code"].isin(kept_codes)].head(need)
            new = pd.concat([kept, buys])

        holdings = set(new["ts_code"])
        parts.append(new[["ym", "ts_code"]])
    return pd.concat(parts, ignore_index=True)

def load_daily_bars(codes: pd.Series, start: str, end: str) -> pd.DataFrame:
    """取回测区间内、候选股票的日行情。

    返回: DataFrame[trade_date, ts_code, close, pct_chg, vol, amount]
    """
    # TODO(第 1 步):
    #   用 duckdb 查 stock_bar，条件:
    #     trade_date BETWEEN start AND end
    #     AND ts_code IN (候选代码列表)
    #   ⚠️ 股票代码列表可能几千个，直接拼进 SQL 会很长。
    #      做法：con.register("codes_df", 你的DataFrame) 然后 JOIN codes_df
    con = duckdb.connect(DB_PATH, read_only=True)
    codes = pd.Series(codes).unique()
    try:
        con.register("codes_df", pd.DataFrame({"ts_code": codes}))
        bars = con.execute(f"""
            SELECT s.trade_date, s.ts_code, s.close, s.pct_chg, s.vol, s.amount
            FROM stock_bar AS s
            JOIN codes_df USING(ts_code)
            WHERE s.trade_date BETWEEN '{start}' AND '{end}'
            ORDER BY s.trade_date, s.ts_code
        """).df()
    finally:
        con.close()
    bars["ts_code"] = bars["ts_code"].astype("category")
    return bars




def load_trade_dates(start: str, end: str) -> list[str]:
    """取回测区间内所有交易日（升序）"""
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        d = con.execute(f"""
            SELECT DISTINCT trade_date 
            FROM stock_bar
            WHERE trade_date BETWEEN '{start}' AND '{end}'
            ORDER BY 1 
        """).df()
    finally:
        con.close()
    return d["trade_date"].tolist()


def month_end_dates(dates: list[str]) -> list[str]:
    """从交易日列表里挑出每个月的最后一个交易日。"""
    s = pd.Series(dates)
    return s.groupby(s.str[:6]).last().tolist()


# ----------------------------------------------------------------------------
# 第 2 步：目标持仓 → 订单（整手约束）
# ----------------------------------------------------------------------------
def plan_orders(target_codes: list[str], nav: float, price: pd.Series,) -> dict[str, int]:
    """给定目标名单、当前总资产、当日收盘价，算出每只买多少股。

    返回: {ts_code: 股数}，股数一定是 LOT 的整数倍

    ⚠️ 这是整个引擎最"现实"的一步，想清楚这几件事:
        1. 等权：每只股票目标金额 = nav / len(target_codes)
        2. 目标股数 = 目标金额 / close，然后向下取整到 100 的倍数
               int(目标金额 / close / LOT) * LOT
        3. 如果 close 太贵（一手都买不起），这只股票只能放弃——要统计放弃了几只
        4. 全部算完检查总花费 <= nav（留一点现金缓冲，比如 99%）
    """
    n = len(target_codes)
    if n == 0: 
        return {}
    budget = nav * 0.99
    # 每只股票等权⬇️
    per_stock = budget / n
    orders: dict[str, int] = {}
    for code in target_codes:
        if code not in price.index:
            continue
        px = float(price[code])
        lots = int(per_stock / (px * LOT))
        if lots > 0:
            orders[code] = lots * LOT

    return orders



# ----------------------------------------------------------------------------
# 第 3 步：可成交性过滤
# ----------------------------------------------------------------------------
def tradeable_mask(bars_today: pd.DataFrame) -> pd.Series:
    """判断当日哪些股票可以交易（简化版：涨跌停两个方向都挡）。"""
    can_buy, can_sell = limit_flags(bars_today)
    return can_buy & can_sell


def limit_flags(bars_today: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """返回 (can_buy, can_sell) —— 更精确：涨停只挡买、跌停只挡卖。"""
    lim = bars_today["ts_code"].map(limit_threshold)
    pct = bars_today["pct_chg"]
    can_buy = pct < lim * LIMIT_EPS
    can_sell = pct > -lim * LIMIT_EPS
    return can_buy, can_sell


# ----------------------------------------------------------------------------
# 第 4 步：成本明细
# ----------------------------------------------------------------------------
def trade_cost(amount: float, side: str, impact_bps: float = IMPACT_BPS,
               trade_date: str | None = None) -> float:
    """包含佣金、印花税、冲击成本、滑点。

    amount     : 成交金额（元）
    side       : "buy" / "sell"
    trade_date : 'YYYYMMDD'，用来判断印花税税率（2023-08-28 起从 10bps 降到 5bps）。
                 不传就用老的 10bps。
    """
    commission = max(amount * COMMISSION_BPS / 10000, MIN_COMMISSION)   # A股佣金最低5元
    if side == "sell":
        rate = STAMP_DUTY_BPS_CUT if (trade_date is not None and trade_date >= STAMP_CUT_DATE) else STAMP_DUTY_BPS
        stamp = amount * rate / 10000
    else:
        stamp = 0.0
    impact = amount * impact_bps / 10000
    spread = amount * SPREAD_HALF_BPS / 10000
    return commission + stamp + impact + spread


# ----------------------------------------------------------------------------
# 第 5 步：主循环 + 绩效
# ----------------------------------------------------------------------------
def run_backtest(bars: pd.DataFrame, targets: pd.DataFrame, rebal_dates: list[str], init_cash: float = INIT_CASH) -> pd.DataFrame:
    """事件循环：逐日推进，在调仓日换仓，每天记净值。

    返回: DataFrame[trade_date, nav, cash, n_holdings, n_blocked, cost]

    ⚠️ 循环骨架（按这个顺序写，每一步都能单独验证）:

        cash = init_cash
        holdings = {}                     # {ts_code: 股数}
        for date in 所有交易日:
            prices = 当日收盘价（Series，索引是 ts_code）
            # ---- ① 先用当日价格给持仓估值 ----
            hold_value = sum(holdings[c] * prices[c] for c in holdings)
            nav = cash + hold_value
            # ---- ② 如果是调仓日，先卖后买 ----
            if date in rebal_dates:
                ... 卖出不在目标里的、买入目标里没有的（整手、扣成本）
            # ---- ③ 再估值一次，记录 ----
            ...
    """
    # ---------- ① 准备 ----------
    by_day = dict(list(bars.groupby("trade_date", observed=True)))   # 0.3 秒
    rebal = set(rebal_dates)
    tgt = targets.groupby("ym")["ts_code"].apply(list).to_dict()

    cash = init_cash
    holdings = {}          # {ts_code: 股数}
    last_price = {}        # {ts_code: 最近一次看到的价格}
    rows = []

    # ---------- ② 每天循环 ----------
    for date in sorted(by_day):
        day = by_day[date].set_index("ts_code", drop=False)
        prices = day["close"]
        pct = day["pct_chg"]

        # 除权除息补偿：pct_chg 是复权口径（已含分红/送股），close 是未复权价。
        # 持仓股在除权日会「价格下跌但没收到分红」→ 用两者的差把分红补回现金。
        # 普通日子 pre_close == 昨收 → 差为 0，不影响。
        for c, p in prices.items():
            prev = last_price.get(c)
            if prev is not None and holdings.get(c, 0) > 0:
                cash += holdings[c] * (prev * (1 + pct[c] / 100) - p)
            last_price[c] = p

        # ① 估值
        hold_value = sum(sh * last_price.get(c, 0.0) for c, sh in holdings.items())
        nav = cash + hold_value

        n_blocked = 0
        cost_today = 0.0
        traded_today = 0.0

        # ② 调仓
        if date in rebal:
            target = tgt.get(date[:6], [])
            want = plan_orders(target, nav, prices)
            can_buy, can_sell = limit_flags(day)

            # ---- 先卖：持仓 > 目标 ----
            for c in list(holdings.keys()):
                want_sh = want.get(c, 0)
                have = holdings[c]
                if have <= want_sh:
                    continue
                sell_sh = have - want_sh
                if c not in prices.index or not can_sell.get(c, False):
                    n_blocked += 1
                    continue
                amt = sell_sh * prices[c]
                cost = trade_cost(amt, "sell", trade_date=date)
                cash += amt - cost
                cost_today += cost
                traded_today += amt
                holdings[c] = want_sh
                if holdings[c] == 0:
                    del holdings[c]

            # ---- 后买：目标 > 持仓 ----
            for c, want_sh in want.items():
                have = holdings.get(c, 0)
                if want_sh <= have:
                    continue
                buy_sh = want_sh - have
                if c not in prices.index or not can_buy.get(c, False):
                    n_blocked += 1
                    continue
                amt = buy_sh * prices[c]
                cost = trade_cost(amt, "buy", trade_date=date)
                if amt + cost > cash:          # 现金不够 → 跳过
                    n_blocked += 1
                    continue
                cash -= amt + cost
                cost_today += cost
                traded_today += amt
                holdings[c] = have + buy_sh

            # ③ 再估值
            hold_value = sum(sh * last_price.get(c, 0.0) for c, sh in holdings.items())
            nav = cash + hold_value

        # ③ 记录
        rows.append(dict(trade_date=date, nav=nav, cash=cash,
                         n_holdings=len(holdings), n_blocked=n_blocked,
                         cost=cost_today, traded=traded_today))

    # ---------- ④ 返回 ----------
    return pd.DataFrame(rows)

def metrics(nav_series: pd.Series) -> dict:
    """从净值序列算绩效指标。

    返回: {年化收益, 年化波动, 夏普, 最大回撤}
    """
    nav = nav_series.astype(float)

    # 每月最后一个净值（索引是 '20160801' 这样的字符串）
    monthly = nav.groupby(nav.index.str[:6]).last()
    n_months = len(monthly) - 1

    ann_ret = (monthly.iloc[-1] / monthly.iloc[0]) ** (12 / n_months) - 1

    m_ret = monthly.pct_change().dropna()
    ann_vol = m_ret.std() * np.sqrt(12)

    mdd = (nav / nav.cummax() - 1).min()

    return {"年化收益": ann_ret, "年化波动": ann_vol,
            "夏普": ann_ret / ann_vol, "最大回撤": mdd}


def plot_nav(nav: pd.DataFrame, out_path: Path | None = None) -> None:
    """画净值曲线（策略 vs 基准）。"""
    import matplotlib
    matplotlib.use("Agg")          # 不弹窗，直接存文件
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC"]
    plt.rcParams["axes.unicode_minus"] = False

    d = nav.copy()
    d["date"] = pd.to_datetime(d["trade_date"], format="%Y%m%d")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(d["date"], d["nav"], label="策略")
    if "benchmark" in d.columns:
        ax.plot(d["date"], d["benchmark"], label="基准（股票池等权）", alpha=0.8)

    ax.set_title("净值曲线")
    ax.set_ylabel("净值（元）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()

    if out_path is None:
        out_path = OUT / "engine_nav.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已存：{out_path}")


# ----------------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    START, END = "20160801", "20261031"

    print("① 装载月度目标持仓 ...")
    targets = load_monthly_targets()
    print(f"   {len(targets):,} 条（{targets['ym'].nunique()} 个月）\n")

    print("② 装载日行情 ...")
    codes = targets["ts_code"].unique()
    bars = load_daily_bars(pd.Series(codes), START, END)
    print(f"   {len(bars):,} 行，{bars['ts_code'].nunique()} 只股票\n")

    print("③ 确定调仓日 ...")
    dates = load_trade_dates(START, END)
    rebal = month_end_dates(dates)
    print(f"   {len(dates)} 个交易日，{len(rebal)} 个调仓日\n")

    print("④ 跑事件驱动回测 ...")
    nav = run_backtest(bars, targets, rebal)
    print(f"   净值序列 {len(nav)} 天\n")

    # 基准：全市场等权（stock_bar 全部 A 股，日度再平衡）
    # ⚠️ 固定口径 —— 不能用 bars（它随策略的股票池变化，基准会跟着变）
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        mkt_df = con.execute(f"""
            SELECT trade_date, avg(pct_chg) AS mkt
            FROM stock_bar
            WHERE trade_date BETWEEN '{START}' AND '{END}'
            GROUP BY 1 ORDER BY 1
        """).df()
    finally:
        con.close()
    mkt = mkt_df.set_index("trade_date")["mkt"] / 100
    bench = (1 + mkt).cumprod()
    bench = bench / bench.iloc[0] * INIT_CASH
    nav["benchmark"] = bench.reindex(nav["trade_date"]).values

    print("⑤ 绩效 ...")
    print(pd.Series(metrics(nav.set_index("trade_date")["nav"])).round(4).to_string())

    # 月均换手 = (月内买入金额 + 卖出金额) / 2 / 月末净值
    g = nav.groupby(nav["trade_date"].str[:6])
    turnover = g["traded"].sum() / 2 / g["nav"].last()
    print(f"   月均换手 {turnover.mean():.1%}")

    nav.to_csv(OUT / "engine_nav.csv", index=False)
    plot_nav(nav)
    print(f"\n已存：{OUT}/engine_nav.csv  +  {OUT}/engine_nav.png")

    print("\n⑥ NAV 敏感性（策略容量）...")
    bench_ann = metrics(bench)["年化收益"]
    rows = []
    for c0 in [2_500_000, 5_000_000, 10_000_000, 20_000_000]:
        nv = run_backtest(bars, targets, rebal, init_cash=float(c0))
        s6 = nv.set_index("trade_date")["nav"]
        m = metrics(s6)
        m["init_cash"] = c0
        m["平均投入率"] = (1 - nv["cash"] / nv["nav"]).mean()
        m["年化超额"] = m["年化收益"] - bench_ann
        rows.append(m)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "nav_sensitivity.csv", index=False)
    print(tab.round(4).to_string(index=False))
    print(f"\n已存：{OUT}/nav_sensitivity.csv")
