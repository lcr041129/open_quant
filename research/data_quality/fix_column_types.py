"""
修复日期列类型不一致（第 4 项检查发现的问题）

pricing_factors.trade_date : BIGINT → VARCHAR
stock_betas.as_of          : BIGINT → VARCHAR

用法：
    cp Data/data.db Data/data.db.bak-20261126   # 先备份！
    ./.venv/bin/python research/data_quality/fix_column_types.py
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
from quant_infra.const import DB_PATH

FIXES = [
    ("pricing_factors", "trade_date"),
    ("stock_betas", "as_of"),
]

if __name__ == "__main__":
    con = duckdb.connect(DB_PATH)          # 可写，不加 read_only
    try:
        for tbl, col in FIXES:
            row = con.execute(f"""
                SELECT data_type FROM information_schema.columns
                WHERE table_name = '{tbl}' AND column_name = '{col}'
            """).fetchone()

            if row is None:
                print(f"—  {tbl}.{col} 不存在，跳过")
                continue

            old = row[0]
            if old == "VARCHAR":
                print(f"—  {tbl}.{col} 已经是 VARCHAR，跳过")
                continue

            n = con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0]
            con.execute(f"ALTER TABLE {tbl} ALTER COLUMN {col} TYPE VARCHAR")
            new = con.execute(f"""
                SELECT data_type FROM information_schema.columns
                WHERE table_name = '{tbl}' AND column_name = '{col}'
            """).fetchone()[0]
            print(f"✅ {tbl}.{col}: {old} → {new}  （{n:,} 行）")

        print("\n复查：")
        print(con.execute("""
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE column_name ILIKE '%date%' OR column_name ILIKE '%\\_of' ESCAPE '\\'
            ORDER BY data_type DESC, table_name
        """).df().to_string(index=False))
    finally:
        con.close()