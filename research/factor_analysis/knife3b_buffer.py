"""
第 ③ 刀的补充实验：持仓缓冲带（buffer zone）降换手

【这一刀留给你写】

背景
----
第 ③ 刀主实验发现：十分位分组下月均换手 **64.65%**，偏高（同类低波因子 20~40%）。
每年为此付出约 1.15%（15bps）~2.3%（30bps）的成本。

目标
----
用「持仓缓冲带」降低换手：已持有的股票只要还没跌出缓冲区，就继续持有，
不因为排名的小幅波动而频繁买卖。

规则（必须严格按这个实现）
----
每月：
  ① 目标只数 target = 本月组 9 的只数（组 9 = q == N_GROUPS-1）
  ② 保留 kept = 上期持仓中，本月 q >= BUFFER_Q 的那些
     （BUFFER_Q 是"卖出阈值"，例如 8 表示跌出前 20% 才卖）
  ③ 卖出 sold = 上期持仓 - kept
  ④ 买入 buys = 从本月组 9 里，挑【尚未持有】的股票，按 resid 从高到低，
                补足到 target 只
  ⑤ 本月持仓 holdings = kept | buys
  ⑥ 换手 turnover = (买入数 + 卖出数) / 2 / 持仓数
  ⑦ 收益 ret = 本月持仓的 next_ret 均值（等权）

**注意：这是一个「有状态」的模拟** —— 本月持仓依赖上月持仓，
必须按时间顺序逐月推进，不能用 groupby 一次性算完。

要走的关键变量
--------------
    holdings  : set，上期持仓（初始 None，首月直接买组 9）
    snapshots : dict，{月份: 该月的小表（以 ts_code 为索引，含 q / resid / next_ret）}

预期结果（我实测过，供你自检）
------------------------------
| BUFFER_Q | 月换手 | 毛年化 | 净年化(30bps) | 净夏普 |
|---|---|---|---|---|
| 9（无缓冲） | 60.1% | +8.61% | +6.30% | 0.33 |
| 8          | 39.7% | +8.83% | +7.29% | 0.39 |
| 7          | 27.9% | +9.12% | +8.03% | 0.44 |
| 6          | 20.8% | +9.20% | +8.39% | 0.47 |
| 5          | 15.9% | +9.29% | +8.67% | 0.49 |

如果算出来和这张表差很多，说明逻辑有问题。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CSV = OUT / "knife1_neutralized.csv"

N_GROUPS = 10
COST_BPS = 7.5              # 单边成本（基点）


def build_snapshots(df):
    """把整张表拆成 {月份: 小表}，小表以 ts_code 为索引

    返回: dict[str, DataFrame]，每个小表含列 resid / q / next_ret
    """
    df = df.copy()
    df["q"] = df.groupby("ym")["resid"].transform(lambda x: pd.qcut(x, N_GROUPS, labels = False))
    return {m : g.set_index("ts_code")[["resid", "q", "next_ret"]] for m, g in df.groupby("ym")}
    


def simulate(snapshots, buffer_q):
    """按缓冲带规则逐月模拟，返回 (换手率 Series, 组合收益 Series)

    参数:
        snapshots : {月份: 小表}
        buffer_q  : 卖出阈值。本月 q >= buffer_q 的持仓继续保留

    返回:
        to  : Series，索引=月份，值=当月换手率
        ret : Series，索引=月份，值=当月等权组合收益
    """
    months = sorted(snapshots)
    holdings = None          # ← 关键：跨月传递的状态
    to_rows, ret_rows = [], []

    for m in months:
        g = snapshots[m]
        target = int((g["q"] == N_GROUPS - 1).sum())     # 本月目标只数

        if holdings is None:
            # TODO(首月): 直接买入组 9，按 resid 从高到低取 target 只
            raise NotImplementedError("待实现：首月建仓")
        else:
            # TODO(保留): kept = 上期持仓中，本月 q >= buffer_q 的那些
            #             （注意：本月可能查不到某只股票，用 g.index 判断）
            # TODO(卖出): sold = holdings - kept
            # TODO(买入): 从本月组9里挑不在 kept 里的，按 resid 降序，补 target - len(kept) 只
            # TODO(更新): holdings = kept | buys
            # TODO(换手): (len(buys) + len(sold)) / 2 / len(holdings)
            raise NotImplementedError("待实现：缓冲带逻辑")

        # TODO(收益): 本月持仓的 next_ret 均值
        raise NotImplementedError("待实现：计算当月收益")

    return pd.Series(to_rows, index=months[:len(to_rows)]), \
           pd.Series(ret_rows, index=months[:len(ret_rows)])


def summarize(ret, to, cost_bps=2 * COST_BPS):
    """汇总：毛年化、净年化、净夏普"""
    gross = (1 + ret).prod() ** (12 / len(ret)) - 1
    net = ret - to * (cost_bps / 10000)
    net_ann = (1 + net).prod() ** (12 / len(net)) - 1
    vol = net.std() * np.sqrt(12)
    return dict(月换手=to.mean(), 毛年化=gross, 净年化=net_ann, 净夏普=net_ann / vol)


if __name__ == "__main__":
    df = pd.read_csv(CSV, dtype={"ym": str, "canon": str})
    print(f"读入 {len(df):,} 行，{df['ym'].nunique()} 个月\n")

    snaps = build_snapshots(df)
    print(f"共 {len(snaps)} 个月快照，第一个月 {sorted(snaps)[0]}\n")

    rows = []
    for bq in [9, 8, 7, 6, 5]:
        to, ret = simulate(snaps, bq)
        s = summarize(ret, to)
        s["卖出阈值"] = f"q>={bq}" + ("（无缓冲）" if bq == N_GROUPS - 1 else "")
        rows.append(s)

    res = pd.DataFrame(rows)[["卖出阈值", "月换手", "毛年化", "净年化", "净夏普"]]
    for c in ["月换手", "毛年化", "净年化"]:
        res[c] = (res[c] * 100).round(2).astype(str) + "%"
    res["净夏普"] = res["净夏普"].round(2)

    print("=== 缓冲带效果对比（30bps 双边成本）===")
    print(res.to_string(index=False))
    res.to_csv(OUT / "knife3b_buffer.csv", index=False)
    print(f"\n已存：{OUT}/knife3b_buffer.csv")
