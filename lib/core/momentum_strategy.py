from datetime import datetime
import pandas as pd
import numpy as np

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
        
        # 获取当前时间，并往前查找days个交易日
        now = datetime.now().strftime("%Y%m%d")
        last_days = (pd.Timestamp(now) - pd.Timedelta(days=2 * self.days)).strftime("%Y%m%d")
        print(f"Current date: {now}, analyzing data from {last_days} to {now}")
        
        monmentum_rates = {}
        for code in self.code_list:
            # print(f"Processing stock code: {code}")
            # Here you would add the logic to analyze the stock based on momentum strategy
            # For example, fetching historical data, calculating momentum indicators, etc.
            # This is a placeholder for demonstration purposes
            df = self.api.get_data(code, start=last_days, end=now, freq='d', fqt=1)

            # 取最后一个交易日的收盘价
            price_cur = df['close'][-1]
            price_20 = df['close'].iloc[-self.days] if len(df) >= self.days else None # 取前N天的收盘价
            if price_20 is None:    # 数据不够N天，跳过
                # print(f"Not enough data for {code} on {date} to calculate {self.days}-day momentum.")
                continue
            else:
                # 计算动量指标
                monmentum_rates[code] = (price_cur - price_20) / price_20 * 100 if price_20 else None

            # print(f"Analyzing yield rate for {code} over {self.days} days : {monmentum_rates[code]}")

        # 根据动量指标进行排序
        sorted_yield = sorted(monmentum_rates.items(), key=lambda x: x[1] if x[1] is not None else float('-inf'), reverse=True)
        # print("Sorted yield rates:", sorted_yield)
        
        if (sorted_yield and sorted_yield[0][1] is not None and sorted_yield[0][1] > 0):
            print(f"Selected stock: {sorted_yield[0][0]} with yield rate: {sorted_yield[0][1]}")
            return sorted_yield[0][0]
        else:
            print(f"{now} clear stock.")
            return None
    
    def get_yield(self, open, close):
        return (close - open) / open * 100
    
    def calc_max_drawdown(self, values):
        values = np.array(values)
        cummax = np.maximum.accumulate(values)
        drawdowns = (values - cummax) / cummax
        return drawdowns.min()

    def backtest(self, initial_cash, start_date, end_date):
        # Implement backtesting logic here
        hs300_cash = {}
        hs300_yield = {}
        monmentum_cash = {}
        monmentum_yield = {}

        # 先处理沪深300收益
        prev_cash = initial_cash
        yield_accum = 0.0
        hs300 = self.api.get_data(code=['沪深300ETF'], start=start_date, end=end_date, freq='d', fqt=1)
        prev_close_price = None
        for date in pd.date_range(start=start_date, end=end_date, freq='D'):
            date = date.strftime("%Y-%m-%d")
            yield_today = 0.0
            df = hs300[hs300.index.strftime("%Y-%m-%d") == date]
            if not df.empty:
                close_price = df['close'].values[0]
                if prev_close_price is not None:
                    yield_today = self.get_yield(prev_close_price, close_price)
                    yield_accum += yield_today
                    prev_cash = prev_cash * (1 + yield_today / 100)
                hs300_cash[date] = prev_cash
                prev_close_price = close_price
            else:
                # 非交易日，资产不变
                hs300_cash[date] = prev_cash

            # 截至当天，总的收益率
            if hs300_cash and date in hs300_cash:
                hs300_yield[date] = yield_accum
                print(f"{date} holding hs300etf, today yield: {yield_today}%, accum yield: {yield_accum}%, total cash: {hs300_cash[date]}")

        # 计算最大回撤等指标可以在这里添加

        print(f"HS300 accum yield: {yield_accum}%")

        # 处理动量策略收益
        # 获取数据
        # 第一天资产为初始资产
        prev_cash = initial_cash
        yield_accum = 0.0   # 累计收益率
        data = {}   # 获取所有股票数据
        for code in self.code_list:
            df = self.api.get_data(code=code, start=start_date, end=end_date, freq='d', fqt=1)
            data[code] = df
        
        # 按时间索引
        current_code = None  # 当前持有股票代码
        for date in pd.date_range(start=start_date, end=end_date, freq='D'):
            date = date.strftime("%Y-%m-%d")

            # 如果不是交易日，则跳过，持有资产为上一日资产
            if all(date not in df.index.strftime("%Y-%m-%d") for df in data.values()):
                monmentum_cash[date] = prev_cash
                continue

            # 选出当天有数据的股票
            for code, df in data.items():
                # 若无当天数据则跳过，如纳斯达克ETF要从2023-09-18才有数据
                if date not in df.index:
                    continue

                # 获取当天数据，包括开盘价、收盘价等
                row = df.loc[date]

                # 计算动量指标
                monmentum_rates = {}
                price_cur = row['close']    # 当天收盘价
                price_20_total = df['close'].loc[:date] if len(df.loc[:date]) >= self.days else None # 取前N天的收盘价序列
                price_20 = df['close'].loc[:date].iloc[-self.days] if len(df.loc[:date]) >= self.days else None # 取前N天的收盘价
                if price_20 is None:    # 数据不够N天，跳过
                    # print(f"Not enough data for {code} on {date} to calculate {self.days}-day momentum.")
                    # 此时，没有收益，资产不变
                    monmentum_cash[date] = prev_cash
                    continue
                else:
                    # 计算20日价格斜率
                    x = np.arange(len(price_20_total))  # 生成索引作为x轴

                    # 线性回归拟合
                    slope, intercept = np.polyfit(x, price_20_total, 1)

                    # 计算预测值
                    y_pred = slope * x + intercept
                    
                    # 计算总平方和
                    ss_tot = np.sum((price_20_total - np.mean(price_20_total))**2)
                    
                    # 计算残差平方和
                    ss_res = np.sum((price_20_total - y_pred)**2)
                    
                    # 计算R²
                    r_squared = 1 - (ss_res / ss_tot)

                    # 计算EWMA
                    ewma = price_20_total.ewm(span=self.days, adjust=False).mean().iloc[-1]

                    # monmentum_rate = slope * r_squared / ewma  # 斜率乘以R²作为动量指标
                    # print(price_20_total)
                    # embed()
                    # print(f"Processing stock code: {code} on {date}")
                    monmentum_rate = (price_cur - price_20) / price_20 * 100
                    monmentum_rates[code] = monmentum_rate
                    # print(f"Analyzing momentum rate for {code} on {date} over {self.days} days : {monmentum_rate}")

                # 汇总当天所有股票的动量指标
                selected_code = None
                if monmentum_rates:
                    # 排序
                    sorted_monmentum = sorted(monmentum_rates.items(), key=lambda x: x[1] if x[1] is not None else float('-inf'), reverse=True)
                    # print("Sorted momentum rates:", sorted_monmentum)
                    # 如果动量指标最高的股票动量值大于0，则买入该股票，否则不清仓
                    if (sorted_monmentum and sorted_monmentum[0][1] is not None and sorted_monmentum[0][1] > 0):
                        selected_code = sorted_monmentum[0][0]
                        # print(f"{date} selected stock: {selected_code} with momentum rate: {sorted_monmentum[0][1]}")
                    else:
                        # 资产为上一次剩余资产
                        current_code = None
                        monmentum_cash[date] = prev_cash
                        print(f"{date} clear stock, and hold cash: {monmentum_cash[date]}")
                        continue
            
                # 如果当前没有持有股票，则买入选中的股票，则当天收益率等于收盘价与开盘价的收益率
                # 如果当前持有股票与选中股票不同，则卖出当前股票，买入选中股票，则当天收益率等于当前股票的收盘价与开盘价的收益率
                # 如果当前持有股票与选中股票相同，则继续持有，则当天收益率等于前一日收盘价与当日收盘价的收益率
                yield_today = 0.0   # 当天收益率
                if current_code is None:
                    current_code = selected_code
                    df = data[current_code] # 获取股票数据
                    row = df.loc[date]  # 获取当天数据
                    open_price = row['open']    # 开盘价
                    close_price = row['close']  # 收盘价
                    yield_today = self.get_yield(open_price, close_price) # 当天收益率
                    prev_cash = prev_cash * (1 + yield_today / 100) # 计算当天资产
                    monmentum_cash[date] = prev_cash # 记录当天资产
                    # print(f"{date} buying stock: {current_code} with daily yield rate: {yield_today}")
                else:
                    if current_code != selected_code:   # 换股
                        current_code = selected_code        
                        df = data[current_code]
                        row = df.loc[date]
                        open_price = row['open']
                        close_price = row['close']
                        yield_today = self.get_yield(open_price, close_price)
                        prev_cash = prev_cash * (1 + yield_today / 100)
                        monmentum_cash[date] = prev_cash
                        # print(f"{date} switching to stock: {current_code} with daily yield rate: {yield_today}")
                    else:
                        current_code = selected_code  # 继续持有
                        df = data[current_code]
                        row = df.loc[date]
                        pre_close_price = df['close'].loc[:date].iloc[-2] if len(df.loc[:date]) >= 2 else None # 取前一天的收盘价
                        if pre_close_price is not None:
                            close_price = row['close']
                            yield_today = self.get_yield(pre_close_price, close_price)
                            prev_cash = prev_cash * (1 + yield_today / 100)
                            monmentum_cash[date] = prev_cash
                            # print(f"{date} holding stock: {current_code} with daily yield rate: {yield_today}")

                    yield_accum += yield_today
                # 截至当天，总的收益率
                if monmentum_cash and date in monmentum_cash:
                    monmentum_yield[date] = yield_accum
                    print(f"{date} holding {current_code}, today yield: {yield_today}%, accum yield: {yield_accum}%, total cash: {monmentum_cash[date]}")
        print(f"Monmentum accum yield: {yield_accum}%")
        

        dates = list(hs300_cash.keys())
        hs300_values = list(hs300_cash.values())
        monmentum_dates = list(monmentum_cash.keys())
        monmentum_values = list(monmentum_cash.values())

        hs300_yield_dates = list(hs300_yield.keys())
        hs300_yield = list(hs300_yield.values())
        monmentum_yield_dates = list(monmentum_yield.keys())
        monmentum_yield = list(monmentum_yield.values())
        
        hs300_max_drawdown = self.calc_max_drawdown(hs300_values)
        monmentum_max_drawdown = self.calc_max_drawdown(monmentum_values)
        print(f"HS300ETF最大回撤率: {hs300_max_drawdown:.2%}")
        print(f"Monmentum最大回撤率: {monmentum_max_drawdown:.2%}")

        # 两张图放在一起
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

        # 资产曲线
        axes[0].plot(dates, hs300_values, linewidth=2, label='HS300ETF')
        axes[0].plot(monmentum_dates, monmentum_values, linewidth=2, label='Monmentum')
        axes[0].set_title('HS300ETF vs Monmentum Backtest')
        axes[0].grid(True, linestyle='--', alpha=0.5)
        axes[0].legend()
        step = max(1, len(dates) // 10)
        axes[0].set_xticks([dates[i] for i in range(0, len(dates), step)])
        axes[0].tick_params(axis='x', rotation=45)

        # 收益率曲线
        axes[1].plot(hs300_yield_dates, hs300_yield, linewidth=2, label='HS300ETF Yield')
        axes[1].plot(monmentum_yield_dates, monmentum_yield, linewidth=2, label='Monmentum Yield')
        axes[1].set_title('HS300ETF vs Monmentum Yield')
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend()
        axes[1].set_xticks([dates[i] for i in range(0, len(dates), step)])
        axes[1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig('./monmentum_backtest.png', dpi=800)
# --- IGNORE ---