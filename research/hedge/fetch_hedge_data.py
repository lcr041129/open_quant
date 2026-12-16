"""任务 5A 数据拉取：中证500 现货 + IC 股指期货（主力映射 + 各合约日行情）

用法（要带上 ~/.zshrc 里的 TS_TOKEN）：
    zsh -c 'source ~/.zshrc; ./.venv/bin/python research/hedge/fetch_hedge_data.py'

写进 DuckDB 的三张表：
    index_data  —— 追加 000905.SH（中证500）日行情【已有 000002.SH】
    fut_mapping —— IC.CFX（主力连续）→ 实际合约 的逐日映射
    fut_daily   —— IC 各合约日行情（open/high/low/close/settle/vol/amount/oi…）
"""
import os
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd
import tushare as ts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from quant_infra.const import DB_PATH  # noqa: E402

START, END = "20180101", "20261231"
INDEX_CODE = "000905.SH"      # 中证500
FUT_CONT = "IC.CFX"           # 中证500 股指期货主力连续（映射表里的代码）
SLEEP = 0.25                  # tushare 限流保护


def main() -> None:
    token = os.getenv("TS_TOKEN")
    if not token:
        raise SystemExit("❌ TS_TOKEN 未设置：请用 zsh -c 'source ~/.zshrc; ...' 运行")
    pro = ts.pro_api(token)

    con = duckdb.connect(DB_PATH)
    try:
        # ---------- 1) 中证500 现货 → index_data ----------
        print("① index_daily 000905.SH ...")
        idx = pro.index_daily(ts_code=INDEX_CODE, start_date=START, end_date=END)
        print(f"   {len(idx)} 行")
        if len(idx):
            con.register("tmp_idx", idx)
            con.execute(f"DELETE FROM index_data WHERE ts_code = '{INDEX_CODE}'")
            con.execute("""
                INSERT INTO index_data
                SELECT ts_code, trade_date, close, open, high, low,
                       pre_close, change, pct_chg, vol, amount
                FROM tmp_idx
            """)
            con.unregister("tmp_idx")
            print("   已写入 index_data")

        # ---------- 2) 主力连续 → 实际合约 的映射 ----------
        print("② fut_mapping IC.CFX ...")
        mp = pro.fut_mapping(ts_code=FUT_CONT, start_date=START, end_date=END)
        print(f"   {len(mp)} 行，{mp['mapping_ts_code'].nunique()} 个合约")
        con.execute("DROP TABLE IF EXISTS fut_mapping")
        con.register("tmp_mp", mp)
        con.execute("CREATE TABLE fut_mapping AS SELECT ts_code, trade_date, mapping_ts_code FROM tmp_mp")
        con.unregister("tmp_mp")
        print("   已写入 fut_mapping")

        # ---------- 3) 各合约日行情 ----------
        print("③ fut_daily（逐合约拉取）...")
        contracts = sorted(mp["mapping_ts_code"].dropna().unique())
        frames = []
        for i, code in enumerate(contracts, 1):
            try:
                d = pro.fut_daily(ts_code=code, start_date=START, end_date=END)
                if len(d):
                    frames.append(d)
            except Exception as e:  # noqa: BLE001
                print(f"   ⚠️ {code} 失败: {e}")
            time.sleep(SLEEP)
            if i % 20 == 0:
                print(f"   {i}/{len(contracts)} ...")
        fut = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        print(f"   {len(fut)} 行，{fut['ts_code'].nunique() if len(fut) else 0} 个合约")
        if len(fut):
            con.execute("DROP TABLE IF EXISTS fut_daily")
            con.register("tmp_fut", fut)
            con.execute("""
                CREATE TABLE fut_daily AS
                SELECT ts_code, trade_date, pre_close, pre_settle, open, high, low,
                       close, settle, change1, change2, vol, amount, oi, oi_chg
                FROM tmp_fut
            """)
            con.unregister("tmp_fut")
            print("   已写入 fut_daily")

        # ---------- 4) 校验 ----------
        print("\n=== 校验 ===")
        for t in ["index_data", "fut_mapping", "fut_daily"]:
            n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            print(f"  {t:<12} {n:>10,}")
        print(con.execute("""
            SELECT ts_code, count(*) AS 天数, min(trade_date) AS 起, max(trade_date) AS 止
            FROM index_data GROUP BY 1 ORDER BY 1
        """).df().to_string(index=False))
        print(con.execute("""
            SELECT count(*) AS 天数, min(trade_date) AS 起, max(trade_date) AS 止
            FROM fut_daily
        """).df().to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()
