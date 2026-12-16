"""任务 5A：画基差 / 年化贴水时序图（+ 按年均值）"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    d = pd.read_csv(OUT / "hedge_basis.csv", dtype={"trade_date": str})
    d["date"] = pd.to_datetime(d["trade_date"])
    d = d.sort_values("date")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1]})

    ax1.plot(d["date"], d["ann_disc"] * 100, lw=0.8, color="tab:blue", alpha=0.4, label="逐日")
    ax1.plot(d["date"], (d["ann_disc"] * 100).rolling(60).mean(), lw=1.5, color="tab:red", label="60日滚动均值")
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_title("中证500 股指期货（IC）年化贴水率")
    ax1.set_ylabel("年化贴水（%，负 = 贴水）")
    ax1.legend()
    ax1.grid(alpha=0.3)

    d["year"] = d["trade_date"].str[:4]
    yr = d.groupby("year")["ann_disc"].mean() * 100
    ax2.bar(yr.index, yr.values, color="tab:orange")
    ax2.axhline(0, color="k", lw=0.6)
    ax2.set_title("按年平均")
    ax2.set_ylabel("年化贴水（%）")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    path = OUT / "hedge_basis.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已存：{path}")


if __name__ == "__main__":
    main()
