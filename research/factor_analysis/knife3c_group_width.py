"""
第 ③ 刀的延伸分析：组合宽度（N_GROUPS）的权衡 + 如何找"合适"的宽度

背景
----
十分位（N_GROUPS=10）组合月换手 60.7%，扣 30bps 成本后净超额仅 0.88%。
放宽组合宽度可以降换手，但也会稀释因子信号。问题是：**多宽才合适？**

本脚本做三件事
--------------
① 网格扫描：N_GROUPS ∈ [2,3,4,5,6,8,10,12,15,20]，算
     换手率 / 毛超额 / 净超额(15,30,50bps) / 净信息比 / 多空收益

② 成本敏感性：在每种成本假设下，哪个 N 的净信息比最高？
     → 回答"最优宽度依赖成本假设吗"

③ 样本外验证（walk-forward）：
     2016-2021 选最优 N（训练期）→ 2022-2026 看它是否依然最好（测试期）
     → 回答"网格搜出来的 N 是不是过拟合"

为什么不能"直接取净信息比最大的 N"
--------------------------------
在**全样本**上挑最大值 = 事后择优（data snooping），必然过拟合。
正确做法：把样本切成训练/测试，在训练期选参数、在测试期验证。
本脚本第 ③ 部分就是干这个的。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CSV = OUT / "knife1_neutralized.csv"

from knife3_cost import build_portfolios, compute_turnover   # 复用你写好的函数

N_GRID = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
COST_SET = [15, 30, 50]          # 双边成本（bps）
SPLIT_YM = "202112"              # 训练/测试切分点（含）

# 说明：build_portfolios / compute_turnover 原本用全局 N_GROUPS。
# 为支持网格扫描，这里用一个补丁版：临时改全局再调用。
import knife3_cost as K


def _set_n(n):
    K.N_GROUPS = n


def metrics(df, n_groups, cost_bps):
    """跑一种组合宽度，返回各项指标"""
    _set_n(n_groups)
    port = build_portfolios(df)
    to = compute_turnover(df)

    port["turnover"] = to.reindex(port["ym"]).values
    port["turnover"] = port["turnover"].fillna(0.0)
    port["net"] = port["ls_ret"] - port["turnover"] * (cost_bps / 10000)

    mkt = df.groupby("ym")["next_ret"].mean()
    ex_gross = (port.set_index("ym")["long_ret"] - mkt).dropna()
    ex_net = ex_gross - port.set_index("ym")["turnover"].reindex(ex_gross.index).fillna(0) * (cost_bps / 10000)

    def ann(s):   return (1 + s).prod() ** (12 / len(s)) - 1
    def ir(s):    return s.mean() / s.std() * np.sqrt(12) if s.std() > 0 else np.nan

    return dict(
        组数=n_groups,
        每组占比=f"{100/n_groups:.0f}%",
        月换手=port["turnover"].mean(),
        多空毛年化=ann(port["ls_ret"]),
        多空净年化=ann(port["net"]),
        多头超额毛=ex_gross.mean() * 12,
        多头超额净=ex_net.mean() * 12,
        净信息比=ir(ex_net),
        _ex_net_series=ex_net,          # 备用（walk-forward 用）
    )


def fmt(df, cols):
    d = df.copy()
    for c in cols:
        d[c] = (d[c] * 100).round(2).astype(str) + "%"
    return d


if __name__ == "__main__":
    df = pd.read_csv(CSV, dtype={"ym": str, "canon": str})
    print(f"读入 {len(df):,} 行，{df['ym'].nunique()} 个月\n")

    # ============ ① 网格扫描 ============
    print("=== ① 组合宽度网格扫描（成本 30bps）===")
    rows = [metrics(df, n, 30) for n in N_GRID]
    tab = pd.DataFrame(rows).drop(columns=["_ex_net_series"])
    print(fmt(tab, ["月换手", "多空毛年化", "多空净年化", "多头超额毛", "多头超额净"]).to_string(index=False))
    tab.to_csv(OUT / "knife3c_grid_30bps.csv", index=False)

    # ============ ② 成本敏感性 ============
    print("\n=== ② 不同成本假设下，哪个宽度净信息比最高 ===")
    best_rows = []
    for cb in COST_SET:
        sub = pd.DataFrame([metrics(df, n, cb) for n in N_GRID]).drop(columns=["_ex_net_series"])
        b = sub.loc[sub["净信息比"].idxmax()]
        best_rows.append(dict(成本bps=cb, 最优组数=int(b["组数"]), 每组占比=b["每组占比"],
                              月换手=b["月换手"], 净超额=b["多头超额净"], 净信息比=b["净信息比"]))
    best = pd.DataFrame(best_rows)
    print(fmt(best, ["月换手", "净超额"]).to_string(index=False))
    best.to_csv(OUT / "knife3c_best_by_cost.csv", index=False)

    # ============ ③ walk-forward 验证 ============
    print(f"\n=== ③ 样本外验证（训练 ≤ {SPLIT_YM}，测试 > {SPLIT_YM}）===")
    train_rows, test_rows = [], []
    for n in N_GRID:
        s = metrics(df, n, 30)["_ex_net_series"]
        tr, te = s[s.index <= SPLIT_YM], s[s.index > SPLIT_YM]
        train_rows.append(dict(组数=n, 训练净信息比=tr.mean() / tr.std() * np.sqrt(12) if tr.std() > 0 else np.nan))
        test_rows.append(dict(组数=n, 测试净超额=te.mean() * 12,
                              测试净信息比=te.mean() / te.std() * np.sqrt(12) if te.std() > 0 else np.nan))
    tr_df = pd.DataFrame(train_rows)
    te_df = pd.DataFrame(test_rows)
    wf = tr_df.merge(te_df, on="组数")
    print(wf.round(3).to_string(index=False))

    best_train = int(wf.loc[wf["训练净信息比"].idxmax(), "组数"])
    row_test = wf[wf["组数"] == best_train].iloc[0]
    print(f"\n  训练期最优宽度: {best_train} 组")
    print(f"  它在测试期的表现: 净超额 {row_test['测试净超额']:.2%}，净信息比 {row_test['测试净信息比']:.2f}")
    rank_in_test = (wf["测试净信息比"] > row_test["测试净信息比"]).sum() + 1
    print(f"  它在测试期 {len(wf)} 个宽度中排第 {rank_in_test}")
    wf.to_csv(OUT / "knife3c_walkforward.csv", index=False)

    print("\n已存：knife3c_grid_30bps.csv / knife3c_best_by_cost.csv / knife3c_walkforward.csv")
