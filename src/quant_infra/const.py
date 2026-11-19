# 存放常量，如指数代码、频率映射、常数
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]

## 指数名称与代码转换
# 沪深300，中证500，中证800、中证1000，全市场
INDEX_NAME_TO_CODE = {
    '中证800': '000906.SH',  ##大中盘（沪深300+中证500）市值前800的股票
    '中证1000': '000852.SH', ## 小盘（中证1000）市值前801-1800的股票
    '全市场': 'all'
}

# pandas datetime频率映射字典
FREQ_MAP = {
    '日度': 'D',
    '周度': 'W',
    '月度': 'M',
}
## 计算单日IC时，最小的样本量
MIN_IC_SIZE = 10

## 默认的用3个标准差来计算极端值的范围
N_SIGMAS = 3

# 达到api限制后，等待的时间（秒）
LIMIT_SLEEP_SECONDS = 15

## 新的写法更加稳健，即使在不同的目录下运行脚本，也能正确找到数据文件
# 数据库路径常量（数据库已迁移至 private_quant）
DB_PATH = str(REPO_ROOT / 'Data' / 'data.db')

# 基础信息存储路径常量
BASIC_INFO_PATH = str(REPO_ROOT / 'Data' / 'Metadata')

## 存储财务数据的更新时间（因为获取时间很久，而且财务数据频率较低，所以单独记录更新时间，避免每次运行都更新财务数据）
FETCH_LOG_PATH = f'{BASIC_INFO_PATH}/fetch_log.csv'
# 设置更新频率，单位为天。财务数据更新频率较低，所以设置为180天（半年）更新一次。
FINANCIAL_RENEW_DAYS = 180
# stock_basic 更新频率，一年更新一次
BASIC_RENEW_DAYS = 365

# 回测开始时间
START_DATE = '20160101'

# 行业信息更新频率，一年更新一次
INDUSTRY_RENEW_DAYS = 365

# ==================== 2026-11 修订新增参数 ====================

# Tushare 下载并发数（原来 n_jobs=-1，多核同时打接口极易触发限流）
DATA_N_JOBS = 4
# 同一进程内两次 API 请求的最小间隔（秒）
API_MIN_INTERVAL = 1.0

# 回测：单边交易成本（单位 bp，即万分之一）
# 佣金 2.5bp + 滑点 10bp = 12.5bp
TRADE_COST_BPS = 12.5
# 判定"封板买不到/卖不掉"的容差：|涨跌幅| >= 涨跌停幅度 × 该系数 视为不可成交
LIMIT_EPS = 0.995
# 上市不足该交易日的股票不参与回测（规避次新股高波动与炒作）
MIN_LIST_DAYS = 250

# 是否使用"历史成分股"（point-in-time）做样本筛选；
# 为 True 但本地没有历史成分文件时，会打印警告并退回"最新成分"行为
USE_POINT_IN_TIME_INDEX = True

# 滚动 beta 参数
BETA_WINDOW = 252       # 回归窗口（交易日）
BETA_MIN_OBS = 120      # 最少样本（配合扩展窗口，兼顾早期覆盖）
BETA_REFIT_EVERY = 60   # 每隔多少个交易日重估一次
# 是否强制全量重算 beta：
#   False = 库里 beta 足够新就复用（日常增量更新时很快）
#   True  = 每次都全量重算（改了因子算法/数据大改后用）
BETA_FULL_REBUILD = False
# 已有 beta 超过这么多"自然日"就自动重算
# 85 自然日 ≈ 60 个交易日，与 BETA_REFIT_EVERY 对齐：
#   保证任意一天的残差，用的都是 60 个交易日以内估出来的 beta
BETA_MAX_AGE_DAYS = 85