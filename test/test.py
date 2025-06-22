import sys
sys.path.append("/workspace/stock_a")

from datetime import datetime
import time
from lib.api.api import API 
from lib.visualization.visualization import StockVis

from IPython import embed

token = '175338f267bdedf2c19e06725d922225642aaa431131bef77b9f5c71'
api = API(token)
vis = StockVis()


def main():
    # 查询基金信息
    try:
        df = api.get_history_daily_fund_codes("黄金ETF","20240101")
        # vis.drawKLine(df)
        vis.drawHAKLine(df)
        # vis.drawMeanLine(df)
        # vis.saveImage('./')


        # if not df.empty:
        #     print(f"=== {df['trade_date'].iloc[0]} 日线数据 ===")
        #     print(df[['ts_code', 'open', 'high', 'low', 'close', 'vol', 'amount']])
        # else:
        #     print("当日数据尚未生成")

        # now = datetime.now().strftime("%H:%M:%S")
        # if "09:30:00" < now < "15:00:00":
        #     data = api.get_stock_codes("600519.SH")
        #     data['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        #     # 打印最新数据
        #     print(f"[{data['timestamp'].iloc[0]}] 价格: {data['price'].iloc[0]} 成交量: {data['volume'].iloc[0]}")
    
        #     # 频率控制
        #     api.sleep()
        # else:
        #     print(f"非交易时间 {now}，等待10分钟...")
        #     time.sleep(600)  # 非交易时段休眠10分钟

    except Exception as e:
        print(f"严重错误: {str(e)}，等待30秒后重试")
        time.sleep(30)

if __name__=='__main__':
    main()

# count = 0
# while count < 10:
#     try:
#         df = api.get_today_daily_stock_codes("159934")
#         print(df[['ts_code', 'open', 'high', 'low', 'close', 'vol', 'amount']])
#         # if not df.empty:
#         #     print(f"=== {df['trade_date'].iloc[0]} 日线数据 ===")
#         #     print(df[['ts_code', 'open', 'high', 'low', 'close', 'vol', 'amount']])
#         # else:
#         #     print("当日数据尚未生成")

#         # now = datetime.now().strftime("%H:%M:%S")
#         # if "09:30:00" < now < "15:00:00":
#         #     data = api.get_stock_codes("600519.SH")
#         #     data['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

#         #     # 打印最新数据
#         #     print(f"[{data['timestamp'].iloc[0]}] 价格: {data['price'].iloc[0]} 成交量: {data['volume'].iloc[0]}")
    
#         #     # 频率控制
#         #     api.sleep()
#         # else:
#         #     print(f"非交易时间 {now}，等待10分钟...")
#         #     time.sleep(600)  # 非交易时段休眠10分钟

#     except Exception as e:
#         print(f"严重错误: {str(e)}，等待30秒后重试")
#         time.sleep(30)

# 获取数据
# ts.set_token('175338f267bdedf2c19e06725d922225642aaa431131bef77b9f5c71')
# pro = ts.pro_api()

# 查询所有股票信息
# data = pro.stock_basic(exchange='', list_status='L', fields='ts_code, symbol, name, area, industry, list_date')
# print(data)
# df = pro.daily(ts_code='600519.SH', start_date='20240214', end_date='20250214')

# 提取核心题材
# concept_data = pro.concept_detail(ts_code='600519.SH')
# core_concept = concept_data['concept_name'].unique()
# print("Core concept: ", core_concept)

# df = df.sort_values('trade_date')
# df.set_index('trade_date', inplace=True)

# # 计算均线
# df['MA5'] = df['close'].rolling(window=5).mean()
# df['MA10'] = df['close'].rolling(window=10).mean()
# df['MA20'] = df['close'].rolling(window=20).mean()

# # 计算MACD
# df['EMA12'] = df['close'].ewm(span=12, adjust=False).mean()
# df['EMA26'] = df['close'].ewm(span=26, adjust=False).mean()
# df['DIF'] = df['EMA12'] - df['EMA26']
# df['DEA'] = df['DIF'].ewm(span=9, adjust=False).mean()
# df['MACD'] = df['DIF'] - df['DEA']

# # 可视化
# plt.figure(figsize=(12, 8))
# plt.subplot(2, 1, 1)
# plt.plot(df['close'], label='Close Price')
# plt.plot(df['MA5'], label='MA5')
# plt.plot(df['MA10'], label='MA10')
# plt.plot(df['MA20'], label='MA20')
# plt.legend()
# plt.title('Stock Price with Moving Averages')

# plt.subplot(2, 1, 2)
# plt.bar(df.index, df['MACD'], label="MACD Histogram", color='gray')
# plt.plot(df['DIF'], label='DIF', color='blue')
# plt.plot(df['DEA'], label='DEA', color='red')
# plt.legend()
# plt.title('MACD Indicator')

# plt.tight_layout()
# plt.savefig('test.png')