"""
数据体检的总入口

用法：
    ./.venv/bin/python research/data_quality/run_checks.py

产出：
    ① 终端打印一张汇总表
    ② 写入 docs/data_health_report.md（可直接放进报告附件）

为什么要这个文件：
    checks.py 里每个检查只是 print 一行结果，看过就没了。
    这里把它们汇总成 DataFrame → 能排序、能统计、能导出 markdown，
    以后新增检查只要往 CHECKS 里加一行，报告自动更新。
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb
import pandas as pd

from quant_infra.const import DB_PATH
from checks import (
    check_duplicate_rows,
    check_daily_coverage,
    check_table_alignment,
    check_column_type_consistency,
    check_extreme_returns,
    check_price_gaps,
    check_ipo_first_day,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "docs" / "data_health_report.md"

STATUS_ICON = {"pass": "✅ pass", "warn": "⚠️ warn", "fail": "❌ fail"}


def run_all(con) -> pd.DataFrame:
    """跑全部检查，返回 7 行 × 3 列（name / status / detail）"""
    results = [
        check_duplicate_rows(con, "index_data"),
        check_daily_coverage(con),
        check_table_alignment(con),
        check_column_type_consistency(con),
        check_extreme_returns(con),
        check_price_gaps(con),
        check_ipo_first_day(con),
    ]
    df = pd.DataFrame(results)[["name", "status", "detail"]]
    df.insert(0, "#", range(1, len(df) + 1))
    return df


def to_markdown(df: pd.DataFrame, db_path: str) -> str:
    """把汇总表渲染成一份可存档的 markdown 报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_pass = (df["status"] == "pass").sum()
    n_warn = (df["status"] == "warn").sum()
    n_fail = (df["status"] == "fail").sum()

    lines = [
        "# 数据体检报告（Data Health Report）",
        "",
        f"> 自动生成于 **{now}**　|　数据库：`{db_path}`",
        f"> 检查项：**{len(df)}**　|　✅ pass **{n_pass}**　⚠️ warn **{n_warn}**　❌ fail **{n_fail}**",
        "",
        "| # | 检查项 | 结果 | 明细 |",
        "|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        detail = str(r["detail"]).replace("|", "\\|")
        lines.append(f"| {r['#']} | {r['name']} | {STATUS_ICON.get(r['status'], r['status'])} | {detail} |")

    lines += [
        "",
        "---",
        "",
        "## 已知未处理的项",
        "",
        "见 [`DATA_ISSUES.md`](DATA_ISSUES.md)。摘要：",
        "",
        "- **`|pct_chg| >= 35%` 的行在下载时被删除**：数据期内上市 3003 只股票中 2409 只（80.2%）缺上市首日",
        "- **`daily_basic` 缺 83,602 条**：几乎全是北交所，Tushare 早期不覆盖，不可修复",
        "- **北交所价格序列断裂**：26 条相邻日跳变 >5 倍（代码迁移所致），已在股票池中剔除北交所",
        "- **ST 状态无法还原历史**：`stock_basic.name` 只有当前名称，属已知近似",
        "",
        "## 复现方式",
        "",
        "```bash",
        "./.venv/bin/python research/data_quality/run_checks.py",
        "```",
        "",
        "每项检查在 `checks.py` 中都有对应的「故障注入」测试（造假数据验证检查器会报警），",
        "详见该文件 `if __name__ == \"__main__\":` 段。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        df = run_all(con)
    finally:
        con.close()

    # ① 终端打印（不带 # 列，省宽度）
    print(df[["name", "status", "detail"]].to_string(index=False, max_colwidth=60))
    print()
    print(f"汇总：{len(df)} 项，"
          f"pass {(df['status']=='pass').sum()}，"
          f"warn {(df['status']=='warn').sum()}，"
          f"fail {(df['status']=='fail').sum()}")

    # ② 写 markdown
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(to_markdown(df, DB_PATH), encoding="utf-8")
    print(f"\n报告已写入：{REPORT_PATH}")
