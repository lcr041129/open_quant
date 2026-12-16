"""universe.py 的单元测试

跑法：
    ./.venv/bin/python -m pytest research/data_quality/test_universe.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb
import pytest

from quant_infra.const import DB_PATH
from universe import get_universe


@pytest.fixture(scope="module")
def con():
    """整个测试文件共用一个只读连接。

    ⚠️ Database 不在仓库里（Data/ 被 .gitignore 排除，1.4GB）。
       没有 Data/data.db 时（例如 GitHub Actions）跳过这些测试。
    """
    if not Path(DB_PATH).exists():
        pytest.skip("Data/data.db 不在仓库里——跳过需要数据库的测试")
    c = duckdb.connect(DB_PATH, read_only=True)
    yield c
    c.close()


# ==================== 测试 1：北交所必须全部剔除 ====================
def test_exclude_bj(con):
    u = get_universe(con, "20240628")
    bj = [c for c in u if c.endswith(".BJ")]
    assert bj == [], f"发现 {len(bj)} 只北交所股票：{bj[:5]}"


# ==================== 测试 2：次新股边界（249 不在 / 250 在）====================
def test_min_list_days_boundary(con):
    """上市第 249 个交易日不在池，第 250 个交易日在池

    必须挑「数据期内上市」的股票：如果挑 600000.SH（1999 年上市），
    它的第 249 个交易日落在数据起点之前，边界就不成立。
    """
    code = "603200.SH"          # 上海洗霸，2017-06-01 上市

    rows = con.execute("""
        WITH cal AS (SELECT DISTINCT trade_date FROM stock_bar),
             d AS (
                SELECT c.trade_date,
                       row_number() OVER (ORDER BY c.trade_date) AS n
                FROM cal c
                WHERE c.trade_date >= (SELECT list_date FROM stock_basic WHERE ts_code = ?)
             )
        SELECT n, trade_date FROM d WHERE n IN (249, 250)
    """, [code]).df()

    day249 = rows.loc[rows["n"] == 249, "trade_date"].item()
    day250 = rows.loc[rows["n"] == 250, "trade_date"].item()

    assert code not in get_universe(con, day249), (
        f"{code} 在上市第 249 个交易日（{day249}）就被纳入了，阈值写少了"
    )
    assert code in get_universe(con, day250), (
        f"{code} 在上市第 250 个交易日（{day250}）没被纳入，阈值写多了"
    )


# ==================== 测试 3：时点正确（不含未来上市股票）====================
def test_point_in_time(con):
    """2020-06-30 的池子里，不能出现 2020-06-30 之后才上市的股票"""
    u = set(get_universe(con, "20200630"))

    later = set(con.execute("""
        SELECT ts_code FROM stock_basic WHERE list_date > '20200630'
    """).df()["ts_code"])

    leaked = u & later
    assert leaked == set(), (
        f"{len(leaked)} 只未来才上市的股票混进了 2020-06-30 的池子：{list(leaked)[:5]}"
    )


# ==================== 测试 4：老股在数据第一天就必须可投 ====================
def test_old_stock_always_included(con):
    """数据起点之前就上市的老股，第一天就应该是可投的

    这是为了抓一个已知 bug：get_universe 的 days_listed 从「数据起点」数，
    而不是从「list_date」数，导致 2016 全年所有股票都被误判为次新。
    """
    code = "600000.SH"          # 浦发银行，1999-11-10 上市

    u = get_universe(con, "20160104")        # 数据第一天

    assert len(u) > 0, "数据第一天股票池为空——老股被误判为次新"
    assert code in u, f"{code} 上市 17 年却在数据第一天被剔除"
