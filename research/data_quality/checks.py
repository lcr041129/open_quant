"""
数据质量检查模块

每项检查是一个函数，统一返回：
    {"name": 检查名, "status": "pass"/"warn"/"fail", "detail": 说明}

设计原则：
    ① 一项检查 = 一个函数
    ② 统一返回格式，方便汇总成体检表
    ③ 只读，绝不写库（read_only=True）
    ④ 阈值写死在代码里，保证可复现
"""
from pathlib import Path
import sys

# 让本文件能 import 到 src/quant_infra
# parents[0]=data_quality, [1]=research, [2]=open_quant（项目根）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
from quant_infra.const import DB_PATH


# ==================== 检查 1：唯一性 ====================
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


# ==================== 检查 2：每日覆盖度 ====================
def check_daily_coverage(con, table="stock_bar", date_col="trade_date"):
    """
    检查 2：每日覆盖股票数是否异常

    做法：按交易日统计股票数，与中位数比较
        最小 >= 中位 * 0.5  → pass
        最小 >= 中位 * 0.1  → warn
        否则                → fail
    """
    df = con.execute(f"""
        SELECT {date_col}, count(*) AS n
        FROM {table}
        GROUP BY {date_col}
        ORDER BY n ASC
    """).df()

    med = df["n"].median()
    n_min = int(df["n"].iloc[0])
    date_min = df[date_col].iloc[0]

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


# ==================== 检查 3：双表对齐 ====================
def check_table_alignment(con, left_table="stock_bar", right_table="daily_basic"):
    """
    检查 3：两张表的 (trade_date, ts_code) 是否对齐

    区分两种情况：
        零散缺失：某些天少几只股票      → warn
        整天缺失：某天右表一条都没有    → fail
    """
    n_left_only = con.execute(f"""
        SELECT count(*) FROM (
            SELECT trade_date, ts_code FROM {left_table}
            EXCEPT
            SELECT trade_date, ts_code FROM {right_table}
        )
    """).fetchone()[0]

    n_right_only = con.execute(f"""
        SELECT count(*) FROM (
            SELECT trade_date, ts_code FROM {right_table}
            EXCEPT
            SELECT trade_date, ts_code FROM {left_table}
        )
    """).fetchone()[0]

    n_days = con.execute(
        f"SELECT count(DISTINCT trade_date) FROM {left_table}"
    ).fetchone()[0]

    n_missing_days = con.execute(f"""
        SELECT count(*) FROM (
            SELECT DISTINCT trade_date FROM {left_table}
            EXCEPT
            SELECT DISTINCT trade_date FROM {right_table}
        )
    """).fetchone()[0]

    if n_left_only == 0 and n_right_only == 0:
        status = "pass"
    elif n_missing_days > 0:
        status = "fail"
    else:
        status = "warn"

    return {
        "name": f"双表对齐 ({left_table} vs {right_table})",
        "status": status,
        "detail": f"{n_days} 个交易日中 {n_missing_days} 天在 {right_table} 完全缺失；"
                  f"另有 {n_left_only:,} + {n_right_only:,} 条零散差异",
    }


# ==================== 检查 4：表结构一致性 ====================
def _fmt_type_group(row):
    """把「类型 + 表数 + 表清单」拼成一行，表太多就省略"""
    tables = row["tables"]
    if row["n_tables"] > 3:
        tables = ", ".join(tables.split(", ")[:3]) + " 等"
    return f"{row['data_type']}（{row['n_tables']} 张：{tables}）"


def check_column_type_consistency(con):
    """
    检查 4：表结构一致性

    两个子检查：
        ① 同一个列名，在不同表里的类型是否一致
           （已发现：trade_date 在 pricing_factors 是 BIGINT，其余 10 张是 VARCHAR）
        ② 日期类列（*date* / *_of / *_ym）是否都存成 VARCHAR
           （已发现：stock_betas.as_of 是 BIGINT）

    为什么重要：日期类型不一致会让 merge / merge_asof 配不上，
    轻则报 "Incompatible merge dtype"，重则静默丢数据。
    """
    # ① 同名列类型是否一致
    df = con.execute("""
        SELECT column_name, data_type, count(*) AS n_tables,
               string_agg(table_name, ', ' ORDER BY table_name) AS tables
        FROM information_schema.columns
        GROUP BY column_name, data_type
        ORDER BY column_name, data_type
    """).df()

    n_cols = df["column_name"].nunique()
    bad = df[df.duplicated("column_name", keep=False)]

    # ② 日期类列的类型
    date_df = con.execute(r"""
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE column_name ILIKE '%date%'
           OR column_name ILIKE '%\_of' ESCAPE '\'
           OR column_name ILIKE '%\_ym' ESCAPE '\'
        ORDER BY table_name, column_name
    """).df()
    date_bad = date_df[date_df["data_type"] != "VARCHAR"]

    if bad.empty and date_bad.empty:
        return {
            "name": "表结构一致性",
            "status": "pass",
            "detail": f"{n_cols} 个列名类型全部一致，{len(date_df)} 个日期列均为 VARCHAR",
        }

    msgs = []
    for name, g in bad.groupby("column_name"):
        msgs.append(f"{name}: " + " / ".join(_fmt_type_group(r) for _, r in g.iterrows()))

    # 只补报 ① 里没覆盖到的（比如 as_of 这种单独命名的列）
    only_here = date_bad[~date_bad["column_name"].isin(bad["column_name"])]
    for _, r in only_here.iterrows():
        msgs.append(f"{r['table_name']}.{r['column_name']}: {r['data_type']}")

    return {
        "name": "表结构一致性",
        "status": "warn",
        "detail": f"{n_cols} 个列名中 {bad['column_name'].nunique()} 个类型不一致；"
                  + "；".join(msgs),
    }


# ==================== 入口 ====================
if __name__ == "__main__":
    # ---------- 真实库 ----------
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        print("[真实库]    ", check_duplicate_rows(con))
        print("[覆盖度]    ", check_daily_coverage(con))
        print("[对齐]      ", check_table_alignment(con))
        print("[结构]      ", check_column_type_consistency(con))
    finally:
        con.close()

    # ---------- 故障注入：验证每个检查器真的能抓到问题 ----------
    mem = duckdb.connect(":memory:")

    # ① 唯一性：造一行重复
    mem.execute("""
        CREATE TABLE t AS SELECT * FROM (VALUES
            ('A', '20260101', 10.0),
            ('A', '20260101', 10.5),
            ('B', '20260101', 20.0)
        ) AS v(ts_code, trade_date, close)
    """)
    print("[假库-唯一] ", check_duplicate_rows(mem, "t"))

    # ② 覆盖度：造一天只有 50 只
    mem.execute("DROP TABLE t")
    mem.execute("""
        CREATE TABLE t AS
        SELECT '20260101' AS trade_date, 'C' || i AS ts_code FROM range(1000) x(i)
        UNION ALL SELECT '20260102', 'C' || i FROM range(1010) x(i)
        UNION ALL SELECT '20260103', 'C' || i FROM range(990)  x(i)
        UNION ALL SELECT '20260104', 'C' || i FROM range(1005) x(i)
        UNION ALL SELECT '20260105', 'C' || i FROM range(50)   x(i)
    """)
    print("[假库-覆盖] ", check_daily_coverage(mem, "t"))

    # ③ 双表对齐：a 有 3 天、b 只有 2 天
    mem.execute("DROP TABLE t")
    mem.execute("""
        CREATE TABLE a AS
        SELECT '2026010' || i AS trade_date, 'X' || j AS ts_code
        FROM range(1,4) t(i), range(3) u(j)
    """)
    mem.execute("""
        CREATE TABLE b AS
        SELECT '2026010' || i AS trade_date, 'X' || j AS ts_code
        FROM range(1,3) t(i), range(3) u(j)
    """)
    print("[假库-对齐] ", check_table_alignment(mem, "a", "b"))

    # ④ 表结构：同名列不同类型
    mem.execute("DROP TABLE a")
    mem.execute("DROP TABLE b")
    mem.execute("CREATE TABLE x AS SELECT '20260101' AS trade_date, 'A' AS code")
    mem.execute("CREATE TABLE y AS SELECT 20260101 AS trade_date, 1 AS other")
    print("[假库-结构] ", check_column_type_consistency(mem))

    mem.close()
