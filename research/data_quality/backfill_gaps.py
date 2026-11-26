"""
补下载 daily_basic 缺失的整日数据

用法：
    source ~/.zshrc          # 确保 TS_TOKEN 已加载
    ./.venv/bin/python research/data_quality/backfill_gaps.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
import pandas as pd
from quant_infra.const import DB_PATH
from quant_infra.get_data import fetch_basic_by_single_date
from quant_infra import db_utils


def find_missing_days(con, table="daily_basic", ref="stock_bar"):
    """找出 ref 表有、table 表整天没有的交易日"""
    return con.execute(f"""
        SELECT trade_date FROM (
            SELECT DISTINCT trade_date FROM {ref}
            EXCEPT
            SELECT DISTINCT trade_date FROM {table}
        ) ORDER BY 1
    """).df()["trade_date"].tolist()


if __name__ == "__main__":
    # ① 先查（只读）
    con = duckdb.connect(DB_PATH, read_only=True)
    days = find_missing_days(con)
    con.close()

    print(f"待补下载 {len(days)} 天：{days}")
    if not days:
        print("没有缺失，无需补")
        sys.exit(0)

    # ② 逐天下载
    frames = []
    for d in days:
        df = fetch_basic_by_single_date(d)
        if df is None or df.empty:
            print(f"  {d}  失败（空）")
            continue
        frames.append(df)
        print(f"  {d}  拿到 {len(df):>5} 行")

    # ③ 合并写入（upsert，重复跑不会造重复行）
    if frames:
        new_data = pd.concat(frames, ignore_index=True)
        db_utils.write_to_db(
            new_data, "daily_basic",
            save_mode="upsert",
            dedup_keys=["ts_code", "trade_date"],
        )
        print(f"\n写入完成：{len(new_data):,} 行")

    # ④ 复查
    con = duckdb.connect(DB_PATH, read_only=True)
    left = find_missing_days(con)
    con.close()
    print(f"复查：仍缺 {len(left)} 天 {left if left else ''}")