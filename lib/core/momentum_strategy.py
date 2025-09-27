from datetime import datetime

from lib.api import API
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC']  # 推荐
from IPython import embed

class MomentumStrategy:
    def __init__(self, code_list, days, api):
        self.code_list = code_list
        self.days = days
        self.api = api

    def run(self):
        if self.code_list is None or len(self.code_list) == 0:
            return None

        if self.days is None or self.days <= 0:
            return None

        yield_rates = {}
        for code in self.code_list:
            print(f"Processing stock code: {code}")
            # Here you would add the logic to analyze the stock based on momentum strategy
            # For example, fetching historical data, calculating momentum indicators, etc.
            # This is a placeholder for demonstration purposes
            # price_cur = self.api.get_data(code, start='20250926')
            price = self.api.get_data(code, start='20250901', end='20250926')

            # 取最后一个交易日的收盘价
            price_cur = price['close'][-1]
            price_20 = price['close'][-self.days] if len(price) >= self.days else None

            # 计算动量指标
            yield_rates[code] = (price_cur - price_20) / price_20 * 100 if price_20 else None

            print(f"Analyzing yield rate for {code} over {self.days} days : {yield_rates[code]}")

        # 根据动量指标进行排序
        sorted_yield = sorted(yield_rates.items(), key=lambda x: x[1] if x[1] is not None else float('-inf'), reverse=True)
        print("Sorted yield rates:", sorted_yield)
        
        if (sorted_yield and sorted_yield[0][1] is not None and sorted_yield[0][1] > 0):
            print(f"Selected stock: {sorted_yield[0][0]} with yield rate: {sorted_yield[0][1]}")
            return sorted_yield[0][0]
        else:
            print("No suitable stock found based on momentum strategy.")
            return None
        

    def backtest(self, initial_cash, start_date, end_date):
        # Implement backtesting logic here
        hs300_cash = {}
        monmentum_cash = {}

        # 先处理沪深300收益
        hs300 = self.api.get_data(code=['沪深300ETF'], start=start_date, end=end_date, freq='d', fqt=1)
        stock_num = initial_cash // hs300['close'][0]
        for data in hs300.itertuples():
            date = str(data.Index).split(' ')[0]
            price = data.close
            hs300_cash[date] = stock_num * price

        # 处理动量策略收益
        # 获取数据
        data = {}
        for code in self.code_list:
            df = self.api.get_data(code=code, start=start_date, end=end_date, freq='d', fqt=1)
            data[code] = df
        
        # 按时间索引
        # day = 0
        for date in range(int(start_date), int(end_date)+1):
            date = datetime.strptime(str(date), "%Y%m%d").strftime("%Y-%m-%d")

            # if day < self.days:
            #     monmentum_cash[date] = initial_cash
            #     day += 1
            #     continue
            
            # 选出当天有数据的股票
            for code, df in data.items():
                if date not in df.index:
                    continue
                if len(df.loc[:date]) >= self.days:
                    embed()
                row = df.loc[date]
                # print(row)
                
                # 计算动量指标
                price_cur = row['close']
                price_20 = df['close'].loc[:date].iloc[-self.days] if len(df.loc[:date]) >= self.days else None
                
                if len(df.loc[:date]) >= self.days:
                    yield_rate = (price_cur - price_20) / price_20 * 100 if price_20 else None
                    
                    data[code].loc[date, 'yield_rate'] = yield_rate
                    print(f"Analyzing yield rate for {code} on {date} over {self.days} days : {yield_rate}")
                
            # 根据动量指标进行排序
        # # 计算动量策略的总收益
        # for code, df in data.items():
        #     df['cumulative_return'] = (1 + df['yield_rate'].fillna(0) / 100).cumprod()
        #     monmentum_cash[date] = initial_cash * df['cumulative_return'].iloc[-1]

        dates = list(hs300_cash.keys())
        values = list(hs300_cash.values())

        plt.figure(figsize=(12, 6))
        plt.plot(dates, values, linewidth=2)  # 去掉 marker，线更清晰
        # plt.xlabel('Date')
        # plt.ylabel('Money')
        plt.title('沪深300ETF Backtest')
        plt.grid(True, linestyle='--', alpha=0.5)

        # 只显示部分 x 轴标签
        step = max(1, len(dates) // 10)
        plt.xticks(dates[::step], rotation=45)

        plt.tight_layout()
        plt.savefig('./monmentum_backtest.png', dpi=800)
        # print("沪深300 backtest results:", current_cash)
# --- IGNORE ---