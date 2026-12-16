"""任务 5A：对冲成本 —— 中证500 股指期货（IC）的基差 / 年化贴水 / 换月成本

输入（DuckDB，由 fetch_hedge_data.py 写入）：
    index_data  (000905.SH 中证500 现货)
    fut_mapping (IC.CFX 主力连续 → 实际合约)
    fut_daily   (IC 各合约日行情)
    fut_basic   (IC 各合约的到期日 delist_date)

输出：终端打印 + research/hedge/output/hedge_basis.csv（逐日基差/贴水）
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from quant_infra.const import DB_PATH  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        m = con.execute("SELECT trade_date, mapping_ts_code FROM fut_mapping").df()
        f = con.execute("""
            SELECT ts_code, trade_date, close, settle, vol, oi
            FROM fut_daily
        """).df()
        s = con.execute("""
            SELECT trade_date, close AS spot FROM index_data WHERE ts_code = '000905.SH'
        """).df()
        b = con.execute("SELECT ts_code, delist_date FROM fut_basic").df()
    finally:
        con.close()

    # 每个交易日：主力合约的期货价 + 现货价 + 到期日
    d = m.merge(f, left_on=["trade_date", "mapping_ts_code"],
                right_on=["trade_date", "ts_code"], how="left")
    d = d.merge(s, on="trade_date", how="left")
    d = d.merge(b, left_on="mapping_ts_code", right_on="ts_code",
                how="left", suffixes=("", "_basic"))
    d["trade_date"] = d["trade_date"].astype(str)
    d["delist_date"] = d["delist_date"].astype(str)
    d["T"] = (pd.to_datetime(d["delist_date"]) - pd.to_datetime(d["trade_date"])).dt.days
    d = d[d["close"].notna() & d["spot"].notna() & (d["T"] > 0)].copy()

    d["basis"] = d["close"] - d["spot"]                       # F − S（元）
    d["basis_pct"] = d["close"] / d["spot"] - 1               # (F/S − 1)
    d["ann_disc"] = d["basis_pct"] * 365 / d["T"]             # 年化（负 = 贴水）

    # 换月：主力合约变了 → 当天用前后两个合约的收盘价算 (F_new − F_old)/S
    d = d.sort_values("trade_date").reset_index(drop=True)
    d["prev_contract"] = d["mapping_ts_code"].shift(1)
    roll = d[d["mapping_ts_code"] != d["prev_contract"]].copy()
    lo = f.rename(columns={"close": "close_old", "ts_code": "contract_old"})
    roll = roll.merge(lo[["trade_date", "contract_old", "close_old"]],
                      left_on=["trade_date", "prev_contract"],
                      right_on=["trade_date", "contract_old"], how="left")
    roll["roll_cost"] = (roll["close"] - roll["close_old"]) / roll["spot"]

    print("=== ① 基差 / 年化贴水 ===")
    print(f"  样本：{len(d)} 个交易日  {d['trade_date'].min()} ~ {d['trade_date'].max()}")
    print(f"  平均基差  {d['basis'].mean():+,.1f} 元   中位 {d['basis'].median():+,.1f} 元")
    print(f"  平均年化贴水 {d['ann_disc'].mean():+.2%}   中位 {d['ann_disc'].median():+.2%}")
    print(f"  贴水天数占比 {(d['ann_disc'] < 0).mean():.1%}")
    print()
    print("  按年（年化贴水均值 / 中位）：")
    d["year"] = d["trade_date"].str[:4]
    yr = d.groupby("year").agg(年化贴水均值=("ann_disc", "mean"),
                               中位=("ann_disc", "median"),
                               天数=("ann_disc", "size"))
    print(yr.round(4).to_string())

    print("\n=== ② 换月成本 ===")
    print(f"  换月次数 {len(roll)}，覆盖 {roll['trade_date'].min()} ~ {roll['trade_date'].max()}")
    print(f"  平均换月成本 {(roll['roll_cost']).mean():+.4%}   中位 {roll['roll_cost'].median():+.4%}")
    print(f"  年化（×12）{(roll['roll_cost']).mean() * 12:+.2%}")

    d.to_csv(OUT / "hedge_basis.csv", index=False)
    roll.to_csv(OUT / "hedge_roll.csv", index=False)
    print(f"\n已存：{OUT}/hedge_basis.csv, hedge_roll.csv")


if __name__ == "__main__":
    main()
