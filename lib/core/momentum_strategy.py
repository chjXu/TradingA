from datetime import datetime
import pandas as pd

from lib.api import API
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC']  # 推荐
plt.rcParams['font.sans-serif'] = ['SimHei']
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
    
    def get_yield(self, open, close):
        return (close - open) / open * 100

    def backtest(self, initial_cash, start_date, end_date):
        # Implement backtesting logic here
        hs300_cash = {}
        monmentum_cash = {}

        # 先处理沪深300收益
        prev_cash = initial_cash
        hs300 = self.api.get_data(code=['沪深300ETF'], start=start_date, end=end_date, freq='d', fqt=1)
        prev_close_price = None
        for date in pd.date_range(start=start_date, end=end_date, freq='D'):
            date = date.strftime("%Y-%m-%d")
            df = hs300[hs300.index.strftime("%Y-%m-%d") == date]
            if not df.empty:
                close_price = df['close'].values[0]
                if prev_close_price is not None:
                    yield_rate = self.get_yield(prev_close_price, close_price)
                    prev_cash = prev_cash * (1 + yield_rate / 100)
                hs300_cash[date] = prev_cash
                prev_close_price = close_price

        # 处理动量策略收益
        # 获取数据
        prev_cash = initial_cash
        data = {}
        for code in self.code_list:
            df = self.api.get_data(code=code, start=start_date, end=end_date, freq='d', fqt=1)
            data[code] = df
        
        # 按时间索引
        current_code = None
        for date in pd.date_range(start=start_date, end=end_date, freq='D'):
            date = date.strftime("%Y-%m-%d")

            # 选出当天有数据的股票
            yield_rates = {}
            for code, df in data.items():
                if date not in df.index:
                    # print(f"No data for {code} on {date}, skipping.")
                    continue
                row = df.loc[date]
                # print(row)
                
                # 计算动量指标
                price_cur = row['close']
                price_20 = df['close'].loc[:date].iloc[-self.days] if len(df.loc[:date]) >= self.days else None
                if len(df.loc[:date]) >= self.days:
                    yield_rate = (price_cur - price_20) / price_20 * 100 if price_20 else None
                    yield_rates[code] = yield_rate
                    # print(f"Analyzing yield rate for {code} on {date} over {self.days} days : {yield_rate}")
                else:
                    monmentum_cash[date] = initial_cash
                    continue

            if not yield_rates:
                # print(f"No stocks with sufficient data on {date}, skipping.")
                continue
            else:  
                sorted_yield = sorted(yield_rates.items(), key=lambda x: x[1] if x[1] is not None else float('-inf'), reverse=True)
                # print("Sorted yield rates:", sorted_yield)
                if (sorted_yield and sorted_yield[0][1] is not None and sorted_yield[0][1] > 0):
                    selected_code = sorted_yield[0][0]
                    # print(f"{date} selected stock: {selected_code} with yield rate: {sorted_yield[0][1]}")
                else:
                    # print(f"No suitable stock found based on momentum strategy on {date}, skipping.")
                    continue

            if current_code is None:
                current_code = selected_code
                df = data[current_code]
                row = df.loc[date]
                open_price = row['open']
                close_price = row['close']
                yield_today = self.get_yield(open_price, close_price)
                prev_cash = prev_cash * (1 + yield_today / 100)
                monmentum_cash[date] = prev_cash
            else:
                if current_code != selected_code:
                    current_code = selected_code    
                    df = data[current_code]
                    row = df.loc[date]
                    open_price = row['open']
                    close_price = row['close']
                    yield_today = self.get_yield(open_price, close_price)
                    prev_cash = prev_cash * (1 + yield_today / 100)
                    monmentum_cash[date] = prev_cash
                else:
                    current_code = selected_code
                    df = data[current_code]
                    row = df.loc[date]
                    pre_close_price = df['close'].loc[:date].iloc[-2] if len(df.loc[:date]) >= 2 else None
                    if pre_close_price is not None:
                        close_price = row['close']
                        yield_today = self.get_yield(pre_close_price, close_price)
                        prev_cash = prev_cash * (1 + yield_today / 100)
                        monmentum_cash[date] = prev_cash

                print(f"{date} holding stock: {current_code} with daily yield rate: {yield_today}")

        dates = list(hs300_cash.keys())
        hs300_values = list(hs300_cash.values())
        monmentum_dates = list(monmentum_cash.keys())
        monmentum_values = list(monmentum_cash.values())

        print("HS300 yeild rates:", (hs300_values[-1] - hs300_values[0]) / hs300_values[0] * 100)
        print("Monmentum yeild rates:", (monmentum_values[-1] - monmentum_values[0]) / monmentum_values[0] * 100)

        plt.figure(figsize=(12, 6))
        plt.plot(dates, hs300_values, linewidth=2, label='HS300ETF')
        plt.plot(monmentum_dates, monmentum_values, linewidth=2, label='Monmentum')
        # plt.xlabel('Date')
        # plt.ylabel('Money')
        plt.title('HS300ETF vs Monmentum Backtest')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()

        # 只显示部分 x 轴标签
        step = max(1, len(dates) // 10)
        plt.xticks(dates[::step], rotation=45)

        plt.tight_layout()
        plt.savefig('./monmentum_backtest.png', dpi=800)
# --- IGNORE ---