"""
第 ③ 刀的补充检验：流动性过滤能不能救「极端低波组」？

背景
----
十分位分析发现一个反常现象：组 9（波动最低的 10%）月均收益 +0.972%，
反而**低于**组 8（+1.117%）和组 7（+1.064%）。

一个假设是：极端低波股里有大量「僵尸股」——长期无人交易、股价死水，
IVOL 很低但并没有低波异象所预期的超额收益。

支持证据：组 9 的中位换手率在所有组里最低（2024-06: 0.78%，组 7 是 0.89%）。

本脚本检验四种处理方式
--------------------
    A. 基准：不做任何处理
    B. 剔除每月换手率最低 20% 的股票
    C. 剔除每月换手率最低 30% 的股票
    D. 把因子对（对数）换手率做截面回归，取残差（正交化）

每种方式都算：
    - 组 9 / 组 8 / 组 7 的平均月收益（看「极端组不如次优组」是否消失）
    - 前 10% / 前 30% 的多头超额（毛 vs 净，30bps）
    - 净信息比
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
import numpy as np
import pandas as pd

from quant_infra.const import DB_PATH

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CSV = OUT / "knife1_neutralized.csv"

N_GROUPS = 10
COST_BPS = 30          # 双边成本假设


def load_panel():
    """月度面板 + 月末换手率"""
    df = pd.read_csv(CSV, dtype={"ym": str, "canon": str},
                     usecols=["ym", "canon", "ts_code", "resid", "next_ret", "ln_mv"])
    con = duckdb.connect(DB_PATH, read_only=True)
    con.register("ms", df[["canon", "ts_code"]].rename(columns={"canon": "trade_date"}))
    liq = con.execute("""
        SELECT ms.ts_code, ms.trade_date, d.turnover_rate
        FROM ms LEFT JOIN daily_basic d
          ON d.ts_code = ms.ts_code AND d.trade_date = ms.trade_date
    """).df()
    con.close()
    df = df.merge(liq.rename(columns={"trade_date": "canon"}),
                  on=["ts_code", "canon"], how="left")
    return df


def add_groups(df, fac_col="resid"):
    d = df.dropna(subset=[fac_col]).copy()
    d["q"] = d.groupby("ym")[fac_col].transform(
        lambda x: pd.qcut(x, N_GROUPS, labels=False))
    return d


def metrics(d, label):
    """给定一个已分好组的表，算各项指标"""
    mkt = d.groupby("ym")["next_ret"].mean()

    # 各组月均收益
    gmean = d.groupby("q")["next_ret"].mean() * 100

    def long_excess(qs):
        r = d[d["q"].isin(qs)].groupby("ym")["next_ret"].mean()
        ex = (r - mkt).dropna()
        gross = ex.mean() * 12
        vol = ex.std() * np.sqrt(12)
        return gross, vol

    # 前 10% 与 前 30% 的毛超额
    ex10_g, ex10_v = long_excess([N_GROUPS - 1])
    ex30_g, ex30_v = long_excess([N_GROUPS - 1, N_GROUPS - 2, N_GROUPS - 3])

    # 换手率：前 10% 组合（无缓冲）
    L = {m: set(g[g["q"] == N_GROUPS - 1]["ts_code"]) for m, g in d.groupby("ym")}
    ms = sorted(L)
    to = pd.Series([len(L[ms[i-1]] - L[ms[i]]) / len(L[ms[i-1]]) for i in range(1, len(ms))])

    net10 = ex10_g - to.mean() * COST_BPS / 10000
    net30 = ex30_g - to.mean() * COST_BPS / 10000
    return {
        "方案": label,
        "组7月均": f"{gmean.get(N_GROUPS-3, np.nan):+.3f}%",
        "组8月均": f"{gmean.get(N_GROUPS-2, np.nan):+.3f}%",
        "组9月均": f"{gmean.get(N_GROUPS-1, np.nan):+.3f}%",
        "前10%超额": f"{ex10_g:.2%}",
        "前10%净IR": round(net10 / ex10_v, 2) if ex10_v > 0 else np.nan,
        "前30%超额": f"{ex30_g:.2%}",
        "前30%净IR": round(net30 / ex30_v, 2) if ex30_v > 0 else np.nan,
        "前10%换手": f"{to.mean():.1%}",
    }


def neutral_against_turnover(df):
    """把 resid 对 ln(换手率) 做逐月截面回归，取残差"""
    out = []
    for m, g in df.groupby("ym"):
        g = g.dropna(subset=["turnover_rate"])
        g = g[g["turnover_rate"] > 0]
        if len(g) < 100:
            continue
        y = g["resid"].to_numpy(float)
        x = np.log(g["turnover_rate"].to_numpy(float))
        X = np.column_stack([np.ones(len(g)), x])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        g = g.copy()
        g["resid_liq"] = y - X @ b
        out.append(g)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    print("① 加载面板 + 月末换手率 ...")
    df = load_panel()
    print(f"   {len(df):,} 行，换手率缺失 {df['turnover_rate'].isna().sum():,} 行\n")

    rows = []

    # A. 基准
    rows.append(metrics(add_groups(df), "A. 基准（不过滤）"))

    # B / C. 剔除低流动性
    for pct in [20, 30]:
        keep = []
        for m, g in df.groupby("ym"):
            thr = g["turnover_rate"].quantile(pct / 100)
            keep.append(g[g["turnover_rate"] > thr])
        sub = pd.concat(keep, ignore_index=True)
        rows.append(metrics(add_groups(sub), f"{'B' if pct==20 else 'C'}. 剔除换手率最低 {pct}%"))

    # D. 对换手率正交化
    dfn = neutral_against_turnover(df)
    rows.append(metrics(add_groups(dfn, "resid_liq"), "D. 因子对换手率正交化"))

    tab = pd.DataFrame(rows)
    print("=== 四种处理方式对比（成本 30bps）===")
    print(tab.to_string(index=False))
    tab.to_csv(OUT / "knife3d_liquidity.csv", index=False)
    print(f"\n已存：{OUT}/knife3d_liquidity.csv")
