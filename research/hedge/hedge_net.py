"""任务 5A 第三步：净收益敏感性

净收益 = w × alpha_多头 − (1 − w) × 年化贴水

w = 净多头暴露（1 = 不对冲，0 = 完全对冲）
alpha_多头 取两个口径：
    面板多头 8.61%/年（report 4.4；含分红、扣 30bps 后为 8.61%？— 取 8.61）
    事件驱动 250 万 6.70%/年（docs/事件回测结果.md）
年化贴水取实测均值 10.42%（2018-01 ~ 2026-12，见 hedge_basis.csv）
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def table(alpha: float, disc: float) -> pd.DataFrame:
    rows = []
    for w in [1.0, 0.8, 0.6, 0.5, 0.0]:
        rows.append({"净多头暴露 w": f"{w:.0%}", "净收益": w * alpha - (1 - w) * disc})
    return pd.DataFrame(rows)


def main() -> None:
    d = pd.read_csv(OUT / "hedge_basis.csv", dtype={"trade_date": str})
    disc = -d["ann_disc"].mean()          # 年化贴水（正数 = 成本）
    print(f"实测年化贴水（均值） {disc:.2%}   中位 {-d['ann_disc'].median():.2%}")
    print(f"年化贴水区间（按年）")
    d["year"] = d["trade_date"].str[:4]
    print((-d.groupby('year')['ann_disc'].mean()).round(4).to_string())

    alphas = {"面板多头 8.61%": 0.0861, "事件驱动 6.70%": 0.0670}
    for name, a in alphas.items():
        print(f"\n=== 净收益敏感性：alpha = {name}，贴水 = {disc:.2%} ===")
        print(table(a, disc).to_string(index=False))

    print("\n=== 敏感性网格：alpha=8.61%，贴水 5% / 10.42% / 15% ===")
    rows = []
    for w in [1.0, 0.8, 0.6, 0.5, 0.0]:
        r = {"w": f"{w:.0%}"}
        for disc2 in [0.05, disc, 0.15]:
            r[f"贴水{disc2:.0%}"] = f"{w*0.0861 - (1-w)*disc2:+.2%}"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    # 保本对冲比例：w*alpha = (1-w)*disc → w = disc/(alpha+disc)
    for name, a in alphas.items():
        w_be = disc / (a + disc)
        print(f"\n{name}: 保本净多头暴露 w* = {w_be:.0%}（再低就亏）")


if __name__ == "__main__":
    main()
