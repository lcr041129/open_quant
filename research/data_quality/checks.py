"""
数据质量检查模块

每项检查是一个函数，统一返回：
    {"name": 检查名, "status": "pass"/"warn"/"fail", "detail": 说明}
"""
from pathlib import Path
import sys

# 让本文件能 import 到 src/quant_infra
# parents[0]=data_quality, [1]=research, [2]=open_quant（项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
from quant_infra.const import DB_PATH


def check_duplicate_rows(con, table="stock_bar"):
    """
    检查 1：主键 (ts_code, trade_date) 是否唯一

    参数
    ----
    con   : duckdb 连接对象（外面建好传进来，方便换库测试）
    table : 表名

    返回
    ----
    dict: {"name": ..., "status": ..., "detail": ...}
    """
    n_dup = con.execute(f"""
        SELECT count(*) FROM (
            SELECT ts_code, trade_date, count(*) AS c
            FROM {table}
            GROUP BY 1, 2
            HAVING c > 1
        )
    """).fetchone()[0]

    return {
        "name": f"唯一性 ({table}: ts_code + trade_date)",
        "status": "pass" if n_dup == 0 else "fail",
        "detail": f"重复 {n_dup} 组",
    }

def check_daily_coverage(con, table = "stock_bar", date_col = "trade_date"):
    """
    检查 2：每日覆盖股票数是否异常

    参数
    ----
    con      : duckdb 连接对象
    table    : 表名
    date_col : 日期列名

    返回
    ----
    dict: {"name": ..., "status": ..., "detail": ...}
    """
    df = con.execute(f"""
    SELECT {date_col}, count(*) AS n
    FROM {table}
    GROUP BY {date_col}
    ORDER BY n ASC
    """).df()

    med = df["n"].median()

    n_min    = int(df["n"].iloc[0])
    date_min = df["trade_date"].iloc[0]

    if n_min >= med * 0.5:
        status = "pass"
    elif n_min >= med * 0.1:
        status = "warn"
    else:
        status = "fail"

    return {
        "name": f"每日覆盖 ({table})",
        "status": status,
        "detail": f"共 {len(df)} 个交易日，每日中位 {med:.0f} 只，最少 {n_min} 只（{date_min}）",
    }

if __name__ == "__main__":
    # ① 在真实库上跑
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        print("[真实库]", check_duplicate_rows(con))
        print("[覆盖度] ", check_daily_coverage(con))
    finally:
        con.close()

    # ② 故障注入：造一张有重复的表，验证检查器真的能抓到
    mem = duckdb.connect(":memory:")          # 内存库，不碰硬盘
    mem.execute("""
        CREATE TABLE t AS SELECT * FROM (VALUES
            ('A', '20260101', 10.0),
            ('A', '20260101', 10.5),
            ('B', '20260101', 20.0)
        ) AS v(ts_code, trade_date, close)
    """)
    print("[假库]  ", check_duplicate_rows(mem, "t"))
        # ③ 故障注入：造一张"有一天严重缺股"的表，验证覆盖度检查能抓到
    mem.execute("DROP TABLE t")
    mem.execute("""
        CREATE TABLE t AS
        SELECT '20260101' AS trade_date, 'C' || i AS ts_code FROM range(1000) x(i)
        UNION ALL SELECT '20260102', 'C' || i FROM range(1010) x(i)
        UNION ALL SELECT '20260103', 'C' || i FROM range(990)  x(i)
        UNION ALL SELECT '20260104', 'C' || i FROM range(1005) x(i)
        UNION ALL SELECT '20260105', 'C' || i FROM range(50)   x(i)
    """)
    print("[假库-覆盖]", check_daily_coverage(mem, "t"))
    mem.close()