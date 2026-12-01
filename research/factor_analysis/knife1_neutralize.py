"""
第 ① 刀：市值中性化

问题：低波因子天然偏大盘股（因子值 = -IVOL，大市值组 IVOL 低 → 因子值高），
      那么多空组合会不会其实是在"买大盘、卖小盘"？

做法：每个月做一次截面回归
          factor_i = a + b · ln(mv_i) + resid_i
      取 resid（残差）作为"剔除市值影响后的因子"，再算 IC。

判据：
    中性化后 IC 基本不变  → 因子有独立于市值的信息 ✅
    中性化后 IC 大幅下降  → 因子主要是市值影子 ❌
    中性化后 IC 上升      → 市值成分是噪声，剔除后更纯 ✅
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb
import numpy as np
import pandas as pd

from quant_infra.const import DB_PATH
from monthly_data import load_monthly_sample

MIN_MONTH_STOCKS = 200


def neutralize_by_size(df: pd.DataFrame) -> pd.DataFrame:
    """逐月把 factor 对 ln_mv 回归，返回带 resid 列的表"""
    out = []
    for ym, g in df.groupby("ym"):
        if len(g) < MIN_MONTH_STOCKS:
            continue
        g = g.copy()
        x = g["ln_mv"].to_numpy(dtype=float)
        y = g["factor"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(g)), x])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ beta
        g["resid"] = y - fitted
        # R²：市值能解释因子多少方差（当月）
        ss_res = ((y - fitted) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        g["r2"] = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        out.append(g)
    return pd.concat(out, ignore_index=True)


def ic_series(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """返回 DataFrame[ym, ic]"""
    rows = []
    for ym, g in sorted(df.groupby("ym")):
        if len(g) < MIN_MONTH_STOCKS:
            continue
        rows.append((ym, np.corrcoef(g[col].rank(), g["next_ret"].rank())[0, 1]))
    return pd.DataFrame(rows, columns=["ym", "ic"])


def summarize(label: str, s: pd.Series) -> dict:
    s = s.dropna()
    ic, sd, n = s.mean(), s.std(), len(s)
    return {
        "口径": label,
        "月度IC": round(ic, 6),
        "ICIR": round(ic / sd, 4),
        "t值": round(ic / sd * np.sqrt(n), 2),
        "期数": n,
        "正IC占比": f"{100 * (s > 0).mean():.1f}%",
    }


if __name__ == "__main__":
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        print("① 加载月度面板（universe 口径）...")
        m = load_monthly_sample(con)
    finally:
        con.close()
    print(f"   {len(m):,} 行，{m['ym'].nunique()} 个月\n")

    print("② 原始因子 vs 市值的相关性（逐月秩相关）")
    rho = m.groupby("ym").apply(
        lambda g: g["factor"].rank().corr(g["ln_mv"].rank()), include_groups=False
    )
    print(f"   均值 {rho.mean():+.4f}  标准差 {rho.std():.4f}  "
          f"范围 [{rho.min():+.3f}, {rho.max():+.3f}]  "
          f"为正 {int((rho > 0).sum())}/{len(rho)} 个月")
    print("   按年份：", {y: round(v, 3) for y, v in rho.groupby(lambda x: x[:4]).mean().items()})
    print("   → 符号反复，说明因子对市值的暴露不稳定")

    print("\n③ 逐月市值中性化（OLS）...")
    mn = neutralize_by_size(m)
    print(f"   完成，平均 R² = {mn['r2'].mean():.4f}"
          f"（市值平均能解释因子 {100*mn['r2'].mean():.1f}% 的截面方差）")

    print("\n④ IC 对比")
    rows = [
        summarize("原始因子", ic_series(mn, "factor")["ic"]),
        summarize("市值中性化后", ic_series(mn, "resid")["ic"]),
    ]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    d_raw, d_neu = ic_series(mn, "factor"), ic_series(mn, "resid")
    s_raw, s_neu = d_raw["ic"], d_neu["ic"]
    print(f"\n   IC 变化：{s_raw.mean():+.6f} → {s_neu.mean():+.6f}"
          f"（{(s_neu.mean() - s_raw.mean()) / abs(s_raw.mean()) * 100:+.1f}%）")

    # 存下来供画图
    # 注：本机未装 pyarrow，故存 CSV 而非 parquet
    out = Path(__file__).resolve().parents[2] / "factor_mining" / "knife_analysis"
    out.mkdir(parents=True, exist_ok=True)
    cmp = d_raw.merge(d_neu, on="ym", suffixes=("_raw", "_neu"))
    cmp.to_csv(out / "knife1_ic_compare.csv", index=False)
    mn[["ts_code", "ym", "canon", "factor", "resid", "mv_q", "ln_mv",
        "next_ret", "ret_m"]].to_csv(out / "knife1_neutralized.csv", index=False)
    print(f"\n   已存：{out}/knife1_ic_compare.csv（逐月 IC 对比）")
    print(f"         {out}/knife1_neutralized.csv（供第②③刀复用）")
