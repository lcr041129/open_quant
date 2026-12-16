"""任务 5A 的"结果"：把 IC 期货空头叠到策略上，做 β 对冲回测

做法（2018-01 ~ 2026-10，样本 = 策略 nav 与期货都有的日子）：
    ① 主力连续期货的"真实日收益"：r_fut_t = F_t(主力合约) / F_{t-1}(同一合约) - 1
       （主力换月时用新合约的前收盘 → 换月成本已含在收益里）
    ② β = 回归 r_nav ~ r_fut 的斜率（全样本，另有滚动 252 日版本防前视）
    ③ 对冲后收益 r_hedge = r_nav - β * r_fut
输出：research/hedge/output/hedge_nav.csv + hedge_nav.png
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from quant_infra.const import DB_PATH  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False


def stats(r: pd.Series) -> dict:
    ann = r.mean() * 252
    vol = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    return dict(年化=ann, 波动=vol, 夏普=ann / vol if vol else np.nan,
                最大回撤=(cum / cum.cummax() - 1).min(),
                t=r.mean() / (r.std() / np.sqrt(len(r))))


def main() -> None:
    con = duckdb.connect(DB_PATH, read_only=True)
    m = con.execute("SELECT trade_date, mapping_ts_code FROM fut_mapping").df()
    fd = con.execute("SELECT ts_code, trade_date, close FROM fut_daily").df()
    con.close()
    nav = pd.read_csv(ROOT / "research/backtest/output/engine_nav.csv",
                      dtype={"trade_date": str})[["trade_date", "nav", "benchmark"]]

    fd = fd.sort_values(["ts_code", "trade_date"])
    fd["prev_close"] = fd.groupby("ts_code")["close"].shift(1)
    mm = m.merge(fd[["ts_code", "trade_date", "close", "prev_close"]],
                 left_on=["mapping_ts_code", "trade_date"],
                 right_on=["ts_code", "trade_date"], how="left").sort_values("trade_date")
    mm["r_fut"] = mm["close"] / mm["prev_close"] - 1
    mm = mm[["trade_date", "r_fut"]].dropna()

    d = nav.merge(mm, on="trade_date").sort_values("trade_date").reset_index(drop=True)
    d["r_nav"] = d["nav"].pct_change()
    d["r_bench"] = d["benchmark"].pct_change()
    d = d.dropna().query("abs(r_nav) < 0.15")

    x, y = d["r_fut"].values, d["r_nav"].values
    b, a = np.polyfit(x, y, 1)
    d["r_hedge"] = d["r_nav"] - b * d["r_fut"]

    # 滚动 β（过去 252 天，shift(1) → 不看当天）
    d["beta_roll"] = (d["r_nav"].rolling(252).cov(d["r_fut"]) /
                      d["r_fut"].rolling(252).var()).shift(1)
    d["r_hedge_roll"] = d["r_nav"] - d["beta_roll"] * d["r_fut"]

    print(f"样本 {d.trade_date.min()} ~ {d.trade_date.max()}，{len(d)} 天")
    print(f"β（全样本回归）= {b:.3f}，alpha 年化 = {a*252:.2%}，R² = {np.corrcoef(x,y)[0,1]**2:.3f}")
    for name, col in [("不对冲", "r_nav"), ("β对冲（全样本β）", "r_hedge"),
                      ("β对冲（滚动252日β）", "r_hedge_roll"),
                      ("全市场等权基准", "r_bench")]:
        s = stats(d[col].dropna())
        print(f"{name:<18} 年化 {s['年化']:+.2%}  波动 {s['波动']:.2%}  夏普 {s['夏普']:+.2f}  "
              f"回撤 {s['最大回撤']:.1%}  t {s['t']:.2f}")

    d.to_csv(OUT / "hedge_nav.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    dd = d.copy()
    ax.plot(pd.to_datetime(dd["trade_date"]), (1 + dd["r_nav"]).cumprod(), label="不对冲")
    ax.plot(pd.to_datetime(dd["trade_date"]), (1 + dd["r_hedge"]).cumprod(), label="β对冲（全样本β）")
    ax.plot(pd.to_datetime(dd["trade_date"]), (1 + dd["r_hedge_roll"]).cumprod(), label="β对冲（滚动β）")
    ax.plot(pd.to_datetime(dd["trade_date"]), (1 + dd["r_bench"]).cumprod(), label="全市场等权", alpha=0.6)
    ax.set_title("策略净值：不对冲 vs β 对冲（2018–2026）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "hedge_nav.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("已存：research/hedge/output/hedge_nav.csv / hedge_nav.png")


if __name__ == "__main__":
    main()
