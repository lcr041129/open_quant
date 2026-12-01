"""时点股票池（point-in-time universe）"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
from quant_infra.const import DB_PATH
from quant_infra.get_data import get_pit_members
from quant_infra import db_utils


def get_universe(con, date, exclude_st=True, exclude_bj=True,
                 min_list_days=250, index_code=None):
    # ① 当天有行情的股票
    codes = set(con.execute("SELECT DISTINCT ts_code FROM stock_bar WHERE trade_date = ?", [date]).df()["ts_code"])

    # ② 剔除北交所
    if exclude_bj:
        codes_BJ = set(con.execute("SELECT ts_code FROM stock_bar WHERE ts_code LIKE '%.BJ'").df()['ts_code'])
        codes -= codes_BJ

    # ③ 剔除次新股
    # 【2026-12-01 修复】原实现把「数据里的第 n 个交易日」当成「上市后第 n 个交易日」，
    # 导致 list_date 早于数据起点的老股（如 1999 年上市的浦发银行）在 2016 年
    # 被误判为次新，整个 2016 年的股票池为空。
    # 修复：list_date 早于数据第一天的，一律视为老股，直接放行。
    old_enough = set(con.execute("""
        WITH cal AS (SELECT DISTINCT trade_date FROM stock_bar)
        SELECT s.ts_code
        FROM stock_basic s
        JOIN cal c ON c.trade_date >= s.list_date AND c.trade_date <= ?
        GROUP BY s.ts_code, s.list_date
        HAVING s.list_date < (SELECT min(trade_date) FROM stock_bar)
            OR count(*) >= ?
    """, [date, min_list_days]).df()["ts_code"])
    codes &= old_enough

    # ④ 剔除 ST
    if exclude_st:
        st_codes = set(con.execute("SELECT ts_code FROM stock_basic WHERE name LIKE '%ST%'").df()['ts_code'])
        codes -= st_codes

    # ⑤ 若指定指数，只保留当月成分股
    if index_code:
        try:
            members = get_pit_members(index_code)
        except Exception as e:
            members = None
            print(f"  ⚠️ 拉取 {index_code} 成分股失败：{type(e).__name__}: {str(e).splitlines()[0]}")
            print(f"     退回「不按指数过滤」口径")

        if members is None or members.empty:
            print(f"  ⚠️ 拿不到 {index_code} 的历史成分股，跳过指数过滤")
        else:
            ym = date[:6]
            month_codes = set(members.loc[members["ym"] == ym, "ts_code"])
            codes &= month_codes

    return sorted(codes)


def build_universe_table(con_write, min_list_days=250, table="universe"):
    """
    把逐日股票池一次性写入数据库表 universe(trade_date, ts_code)

    为什么用一条 SQL 而不是逐天调用 get_universe()：
        逐天循环 = 2640 次查询，实测约 7 分钟
        一条 SQL = 窗口函数一次算完所有 (日期, 股票) 的上市天数，实测 1.2 秒

    为什么落表而不是每次现算：
        ① 因子评估 / 回测可以直接 JOIN，不需要 import 本模块
        ② 通过数据库表解耦，两个模块不互相依赖

    与 get_universe() 的差异：
        本函数用 SQL 复刻了 get_universe 的剔除规则，但【不支持 index_code】。
        需要按指数分域时，请改用逐日调用 get_universe(..., index_code=...)。
    """
    sql = f"""
    WITH cal AS (SELECT DISTINCT trade_date FROM stock_bar),
         listed AS (
            SELECT c.trade_date, b.ts_code,
                   count(*) OVER (PARTITION BY b.ts_code ORDER BY c.trade_date) AS days_listed
            FROM cal c
            JOIN stock_basic b ON c.trade_date >= b.list_date
         )
    SELECT h.trade_date, h.ts_code
    FROM stock_bar h
    JOIN listed l ON h.trade_date = l.trade_date AND h.ts_code = l.ts_code
    JOIN stock_basic b ON b.ts_code = h.ts_code
    WHERE h.ts_code NOT LIKE '%.BJ'
      AND (
            b.list_date < (SELECT min(trade_date) FROM stock_bar)
            OR l.days_listed >= {min_list_days}
          )
      AND b.name NOT LIKE '%ST%'
    """
    df = con_write.execute(sql).df()
    print(f"算出 {len(df):,} 行（日期×股票）")
    db_utils.write_to_db(df, table, save_mode="replace")
    return df


if __name__ == "__main__":
    # ---------- 单日验证（只读）----------
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        for d in ["20200630", "20240628"]:
            u = get_universe(con, d, exclude_st=True, exclude_bj=True,
                             min_list_days=250, index_code=None)
            print(f"{d}: {len(u)} 只，前3={u[:3]}")
    finally:
        con.close()

    # ---------- 落表（需要写权限；跑前请关闭 DBeaver）----------
    print("\n=== 构建 universe 表 ===")
    con_w = duckdb.connect(DB_PATH)          # 注意：不加 read_only
    try:
        build_universe_table(con_w)

        print("\n复查：")
        print(con_w.execute("""
            SELECT count(*) AS 行数,
                   count(DISTINCT trade_date) AS 覆盖天数,
                   count(DISTINCT ts_code) AS 覆盖股票数
            FROM universe
        """).df().to_string(index=False))

        for d in ["20200630", "20240628"]:
            n = con_w.execute(
                f"SELECT count(*) FROM universe WHERE trade_date='{d}'"
            ).fetchone()[0]
            print(f"  {d}: {n} 只")
    finally:
        con_w.close()