"""一键复现：数据体检 → 因子研究 → 事件驱动回测

用法（在仓库根目录）：
    ./.venv/bin/python research/run_all.py

前置条件：
    - Data/data.db（DuckDB，约 1.4GB）已存在
    - pip install -e .（依赖见 pyproject.toml）

产出（都在 docs/ 和 research/.../output/）：
    docs/data_health_report.md
    research/factor_analysis/output/knife1_neutralized.csv（55MB，未入库）
    research/factor_analysis/output/knife*.csv
    research/backtest/output/engine_nav.csv / engine_nav.png / nav_sensitivity.csv
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS = [
    ("数据体检", "research/data_quality/run_checks.py"),
    ("第①刀 市值中性化", "research/factor_analysis/knife1_neutralize.py"),
    ("第②刀 分域 IC", "research/factor_analysis/knife2_by_size.py"),
    ("第③刀 成本 / 换手", "research/factor_analysis/knife3_cost.py"),
    ("第③刀 宽度网格", "research/factor_analysis/knife3c_group_width.py"),
    ("第③刀 流动性过滤", "research/factor_analysis/knife3d_liquidity.py"),
    ("任务4 MAX 正交化", "research/factor_analysis/knife4_orthogonal.py"),
    ("任务4.5 事件驱动回测", "research/backtest/engine.py"),
]


def main() -> None:
    t0 = time.time()
    for name, script in STEPS:
        print("\n" + "=" * 64)
        print(f"[{name}]  {script}")
        print("=" * 64, flush=True)
        r = subprocess.run([sys.executable, script], cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(f"❌ 失败：{name}（退出码 {r.returncode}）")
    print(f"\n✅ 全部完成，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
