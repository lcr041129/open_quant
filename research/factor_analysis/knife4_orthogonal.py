"""
任务 4：MAX 对照组 —— 证明特质波动率不是"彩票偏好"的影子

【这一刀留给你写】

要回答的质疑
------------
面试官/审稿人必问：Bali, Cakici & Whitelaw (2011) 提出 MAX 因子（上月最大单日收益），
认为低波异象的收益其实来自"彩票偏好"——投资者为"小概率暴涨"付溢价，高 MAX 股票被高估、
后续跑输。**你的 IVOL 会不会只是 MAX 的另一种度量？**

逻辑上确实重叠：波动率高的股票，最大单日涨幅自然也高。

五个候选因子（全部要测，不许只报显著的）
--------------------------------------
| # | 因子 | 定义（每月/每股） | 预期方向 |
|---|---|---|---|
| 1 | **MAX** | 当月日 `pct_chg` 的最大值 | 高 MAX = 彩票 = 后续差 → 取负 |
| 2 | **特质偏度** | 当月日 `resid` 的偏度 | 正偏 = 暴涨概率大 → 取负 |
| 3 | **特质峰度** | 当月日 `resid` 的峰度 | 高峰度 = 极端事件多 → 取负 |
| 4 | **换手率波动** | 当月日 `turnover_rate` 的标准差 | 不稳定 → 取负 |
| 5 | **Amihud 非流动性** | 当月 `mean(|pct_chg|/100 / amount)` | 流动性溢价 → 取正（存疑） |

⚠️ 方向说明：正交化时**符号不影响残差的解释力（R²）**，但影响 IC 的正负。
为便于阅读，统一翻成"越大越好"，与 `resid`（−IVOL）同向。

============================================================
🔒 预登记参数（动手前写死，跑完不许改）
============================================================
- 因子窗口：单个月（该月全部交易日）
- 每月最少交易日：15 天（不足则该股该月弃用）
- 样本期：2016-08 ~ 2026-10（全部 123 个月）
- 分位数：每月按因子分 10 组
- 成本假设：双边 30 bps
- 候选因子数量：**5 个**（不多不少）
- 判定标准：正交化后 residual IC 的 **t 值 > 2** 才算"提供独立信息"

⚠️ **不许**因为结果不显著而：换窗口 / 换样本期 / 换分组方式 / 只报某一个。
   一旦改了，就是 p-hacking，报告里必须写明"我改了参数"，那样反而不如不做。

数据来源
--------
- `stock_bar`：`pct_chg`（MAX、Amihud）、`amount`（Amihud）
- `stock_resids`：`resid`（特质偏度、特质峰度）
- `daily_basic`：`turnover_rate`（换手率波动）
- 月度面板 `output/knife1_neutralized.csv`：提供 `(ym, ts_code, resid, next_ret)`

预期产出（报告第 6 节）
--------------------
| 候选因子 | 与 IVOL 秩相关 | 正交化后 residual IC | t 值 | 结论 |
|---|---|---|---|---|
| MAX | ? | ? | ? | ? |
| ... | | | | |

**提前接受**：很可能全部不显著。不显著也是好结论——"spec_vol 已包含 MAX 等信息"。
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
MIN_DAYS = 15          # 每月至少多少个交易日
COST_BPS = 30


def build_candidate_factors() -> pd.DataFrame:
    """从数据库算出 5 个候选因子（月度）
    """
    # df_1从stock_bar算MAX、非流动性amihud
    # df_2从stock_resids算偏度和峰度
    # df_3从daily_basic算换手率波动
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        df = con.execute("""
            WITH bar AS (
                SELECT substr(trade_date, 1, 6) AS ym, ts_code, max(pct_chg) AS MAX, count(*) AS nd, avg(abs(pct_chg)/100.0/amount) FILTER (WHERE amount>0) AS amihud
                FROM stock_bar
                GROUP BY 1,2 HAVING count(*) >= 15
            ),
            res AS (
                SELECT substr(trade_date,1,6) AS ym, ts_code, skewness(resid) AS 特质偏度, kurtosis(resid) AS 特质峰度
                FROM stock_resids
                GROUP BY 1,2
                HAVING count(*) >= 15
            ),
            basic AS(
                SELECT substr(trade_date,1,6) AS ym, ts_code, stddev_samp(turnover_rate) AS 换手波动
                FROM daily_basic
                GROUP BY 1,2
                HAVING count(*) >= 15
            )
            SELECT bar.ym, bar.ts_code, bar.MAX, bar.nd, bar.amihud, res.特质偏度, res.特质峰度, basic.换手波动
            FROM bar
            LEFT JOIN res ON res.ym = bar.ym AND res.ts_code = bar.ts_code
            LEFT JOIN basic ON basic.ym = bar.ym AND basic.ts_code = bar.ts_code
        """).df()
    finally:
        con.close()
    return df
    

def merge_with_panel(facs: pd.DataFrame) -> pd.DataFrame:
    """把候选因子贴到月度面板上（按 ym + ts_code 左连接）"""
    panel = pd.read_csv(CSV, dtype={"ym": str}, usecols=["ym", "ts_code", "resid", "next_ret"])
    m = panel.merge(facs, on=["ym", "ts_code"], how="left")
    return m


def rank_corr_with_ivol(df, col):
    """每月算候选因子与 IVOL 因子的秩相关"""
    out = {}
    for ym, g in df.groupby("ym"):
        g = g.dropna(subset=[col, "resid"])       # ← 别忘了
        if len(g) < 200:
            continue
        out[ym] = g[col].rank().corr(g["resid"].rank())
    return pd.Series(out)


def orthogonalize(df: pd.DataFrame, ctrl_col: str) -> pd.Series:
    """每月把 resid 对 ctrl_col 做截面回归，返回残差"""
    out = []
    for ym, g in df.groupby("ym"):
        g = g.dropna(subset=[ctrl_col, "resid"])     # ← 别忘了（否则 SVD 不收敛）
        if len(g) < 200:
            continue
        y = g["resid"].to_numpy(float)
        x = g[ctrl_col].to_numpy(float)
        X = np.column_stack([np.ones(len(g)), x])    # ← 必须有截距
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.append(pd.Series(y - X @ beta, index=g.index))
    return pd.concat(out).sort_index()


def residual_ic(df: pd.DataFrame, resid_col: str) -> pd.Series:
    """每月算残差与 next_ret 的 Rank IC"""
    rows = {}
    for ym, g in df.groupby("ym"):
        if len(g) < 200: 
            continue
        rows[ym] = g["next_ret"].rank().corr(g[resid_col].rank())
    return pd.Series(rows)

if __name__ == "__main__":
    print("① 构造 5 个候选因子 ...")
    facs = build_candidate_factors()
    print(f"{len(facs):,} 行，{facs['ym'].nunique()} 个月\n")

    df = merge_with_panel(facs)
    print(f"② 贴到月度面板：{len(df):,} 行，各因子缺失数：")
    print(df[["MAX", "特质偏度", "特质峰度", "换手波动", "amihud"]].isna().sum().to_string())
    print()

    # ③ 基准：原始 IVOL 的 IC（不做任何正交化）
    #    没有这一行，读者看到"残差 IC 0.0535"不知道是降了还是升了
    ic_base = residual_ic(df.assign(res=df["resid"]), "res")
    t_base = ic_base.mean() / ic_base.std() * np.sqrt(len(ic_base))
    print(f"③ 基准（原始 IVOL，未正交化）：IC {ic_base.mean():+.4f}   t = {t_base:.2f}\n")

    rows = []
    for col, label in [("MAX", "MAX"), ("特质偏度", "特质偏度"),
                       ("特质峰度", "特质峰度"), ("换手波动", "换手率波动"),
                       ("amihud", "Amihud 非流动性")]:
        rho = rank_corr_with_ivol(df, col)
        resid_max = orthogonalize(df, col)
        d2 = df.assign(res = resid_max)
        ic = residual_ic(d2, "res")
        rows.append(dict(候选因子=label,
                         与IVOL秩相关=round(rho.mean(), 4),
                         残差IC=round(ic.mean(), 4),
                         残差t值=round(ic.mean() / ic.std() * np.sqrt(len(ic)), 2),
                         # 保留率 = 残差 IC / 原始 IC
                         IC保留率=f"{100 * ic.mean() / ic_base.mean():.1f}%"))

    tab = pd.DataFrame(rows)
    print("=== 任务 4 结果（5 个候选因子全部列出）===")
    print(tab.to_string(index=False))
    tab.to_csv(OUT / "knife4_orthogonal.csv", index=False)
    print(f"\n已存：{OUT}/knife4_orthogonal.csv")
