"""research/backtest/engine.py 的单元测试（**不依赖数据库**）

跑法：
    ./.venv/bin/python -m pytest tests/ -q
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "research" / "backtest" / "engine.py"

_spec = importlib.util.spec_from_file_location("backtest_engine", ENGINE_PATH)
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)


# ---------------- month_end_dates ----------------
def test_month_end_dates():
    dates = ["20240102", "20240131", "20240201", "20240229", "20240301", "20240329"]
    assert engine.month_end_dates(dates) == ["20240131", "20240229", "20240329"]


def test_month_end_dates_empty():
    assert engine.month_end_dates([]) == []


# ---------------- plan_orders ----------------
def test_plan_orders_equal_weight_lots():
    price = pd.Series({"A": 10.0, "B": 20.0, "C": 5000.0})
    orders = engine.plan_orders(["A", "B", "C"], 1_000_000, price)

    # 每只预算 = 1,000,000 * 0.99 / 3 = 330,000
    #   A: 330000 / 10 / 100 = 330 手  → 33,000 股
    #   B: 330000 / 20 / 100 = 165 手  → 16,500 股
    #   C: 330000 / 500000 = 0.66 手   → 买不起一手 → 放弃
    assert orders["A"] == 33_000
    assert orders["B"] == 16_500
    assert "C" not in orders
    assert all(v % engine.LOT == 0 for v in orders.values())


def test_plan_orders_skips_missing_price():
    price = pd.Series({"A": 10.0})
    orders = engine.plan_orders(["A", "B"], 1_000_000, price)
    assert set(orders) == {"A"}


def test_plan_orders_empty():
    assert engine.plan_orders([], 1_000_000, pd.Series(dtype=float)) == {}


def test_plan_orders_total_cost_le_nav():
    price = pd.Series({"A": 10.0, "B": 5.0})
    orders = engine.plan_orders(["A", "B"], 1_000_000, price)
    assert sum(v * price[c] for c, v in orders.items()) <= 1_000_000


# ---------------- limit_flags / tradeable_mask ----------------
def test_limit_flags():
    day = pd.DataFrame({
        "ts_code": ["600000.SH", "600001.SH", "300001.SZ", "688001.SH"],
        "pct_chg": [10.0, -10.0, 19.95, 15.0],
    })
    can_buy, can_sell = engine.limit_flags(day)
    # 600000 涨停（10%）→ 不能买；600001 跌停 → 不能卖
    # 300001（创业板 20%）涨 19.95% → 不能买；688001（科创板 20%）涨 15% → 正常
    assert list(can_buy) == [False, True, False, True]
    # 涨停只挡买、跌停只挡卖：300001 涨停但能卖；600001 跌停但能买
    assert list(can_sell) == [True, False, True, True]


def test_tradeable_mask_is_both_directions():
    day = pd.DataFrame({"ts_code": ["600000.SH", "600001.SH"], "pct_chg": [10.0, 0.0]})
    assert list(engine.tradeable_mask(day)) == [False, True]


# ---------------- trade_cost ----------------
def test_trade_cost_minimum_commission():
    # 小额订单：佣金被「最低 5 元」顶起来
    # 1000 元 × 2.5bps = 0.25 → max(0.25, 5) = 5；再加 5bps 价差 = 0.5
    assert engine.trade_cost(1_000, "buy") == pytest.approx(5.5)


def test_trade_cost_stamp_duty_cut():
    # 10 万元：佣金 25 + 价差 50 = 75（买）
    assert engine.trade_cost(100_000, "buy", trade_date="20240101") == pytest.approx(75.0)
    # 卖出：2023-08-28 之前印花税 10bps（+100）、之后 5bps（+50）
    assert engine.trade_cost(100_000, "sell", trade_date="20230601") == pytest.approx(175.0)
    assert engine.trade_cost(100_000, "sell", trade_date="20240101") == pytest.approx(125.0)
    # 不传 trade_date → 沿用老税率 10bps
    assert engine.trade_cost(100_000, "sell") == pytest.approx(175.0)


# ---------------- metrics ----------------
def test_metrics():
    rets = [0.10, -0.10, 0.20]
    vals = [100.0]
    for r in rets:
        vals.append(vals[-1] * (1 + r))
    s = pd.Series(vals, index=["20240131", "20240229", "20240331", "20240430"])

    m = engine.metrics(s)
    assert m["年化收益"] == pytest.approx((vals[-1] / vals[0]) ** (12 / 3) - 1)
    assert m["年化波动"] == pytest.approx(pd.Series(rets).std() * np.sqrt(12))
    assert m["最大回撤"] == pytest.approx((s / s.cummax() - 1).min())
    assert m["夏普"] == pytest.approx(m["年化收益"] / m["年化波动"])


# ---------------- run_backtest：除权除息现金补偿 ----------------
def test_run_backtest_dividend_compensation():
    """除权日：价格从 10 掉到 9.5（pct_chg=0，因为除权后的 pre_close 也是 9.5）。
    没有补偿 → 净值掉 5%；有补偿 → 净值基本不变。"""
    bars = pd.DataFrame({
        "trade_date": ["20240130", "20240131"],
        "ts_code": ["A", "A"],
        "close": [10.0, 9.5],
        "pct_chg": [0.0, 0.0],
    })
    targets = pd.DataFrame({"ym": ["202401"], "ts_code": ["A"]})
    nav = engine.run_backtest(bars, targets, ["20240130"], init_cash=1_000_000)

    v = nav.set_index("trade_date")["nav"]
    # 若没有分红补偿，1/31 的净值会比 1/30 低约 5%
    assert v["20240131"] / v["20240130"] > 0.999
    assert v["20240131"] / v["20240130"] < 1.001
