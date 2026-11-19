from quant_infra.db_utils import read_sql

# 从数据库里查前 100 行数据
df = read_sql("SELECT * FROM stock_bar LIMIT 100")
print(df)