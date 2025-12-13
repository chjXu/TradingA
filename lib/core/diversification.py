from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from lib.api import API
from IPython import embed


# 多元化投资策略
class Diversification:
    def __init__(self, 
                 init_money: float = 1000000,
                 code_list=None, 
                 percent_list=None, 
                 cycle='yearly', 
                 api: API=None):
        self.init_money = init_money
        self.code_list = code_list 
        self.percent_list = percent_list
        self.cycle = cycle
        self.api = api

    def run(self, start_date, end_date):
        if self.code_list is None or len(self.code_list) == 0:
            raise ValueError("code_list must contain at least one code.")
        
        if self.percent_list is None or len(self.percent_list) != len(self.code_list):
            raise ValueError("percent_list must have the same length as code_list.")

        # 根据仓位和初始资金计算每个代码的初始资金分配
        code_money = {} # 存储每个code的持仓价值
        for code, pct in zip(self.code_list, self.percent_list):
            code_money[code] = self.init_money * pct
        dataset = []
        date_money = {} # 存储每个日期的总市值
        total_money = self.init_money
        prev_code_close_price = {}
        code_yield_rate = {}
        date_yield_rate = {}
        percent_code = {}

        for code in self.code_list:
            # 获取code起始时间到结束时间的数据
            df = self.api.get_data(code, start=start_date, end=end_date)
            prev_code_close_price[code] = 0.0
            dataset.append(df)

        '''
        按照日期遍历dataset数据，计算每个code的持仓价值并合并
        若self.cycle为None，则不进行调仓，保持初始资金分配不变
        若self.cycle为daily，则每一天重新按固定比例调仓
        若self.cycle为weekly，则每周一重新按固定比例调仓
        若self.cycle为monthly，则每月第一天重新按固定比例调仓
        若self.cycle为half-yearly，则每年1月1日和7月1日重新按固定比例调仓
        若self.cycle为yearly，则每年1月1日重新按固定比例调仓
        计算每个交易日的总市值，并存储在dataset中
        '''
        for date in pd.date_range(start=start_date, end=end_date, freq='D'):
            date_str = date.strftime('%Y-%m-%d')

            # 第一天
            if date_str == start_date:
                date_money[date_str] = self.init_money
                # 初始化仓位配置
                for code in enumerate(self.code_list):
                    prev_code_close_price[code] = 0.0
                continue
            
            # 判断是否需要调仓
            rebalance = False
            if self.cycle is None:
                rebalance = False
            elif self.cycle == 'daily':
                rebalance = True
            elif self.cycle == 'weekly' and date.weekday() == 0:
                rebalance = True
            elif self.cycle == 'monthly' and date.day == 1: 
                rebalance = True
            elif self.cycle == 'half-yearly' and date.month in [1, 7] and date.day == 1:
                rebalance = True
            elif self.cycle == 'yearly' and date.month == 1 and date.day == 1:
                rebalance = True

            # 计算当天每个code的持仓价值
            for i, code in enumerate(self.code_list):
                df = dataset[i]
                # 获取当天的收盘价,若无数据则跳过
                row = df[df.index.strftime("%Y-%m-%d") == date_str]

                if not row.empty:
                    close_price = row['close'].values[0]
                    if prev_code_close_price[code] > 0:
                        prev_close_price = prev_code_close_price[code]
                    else:
                        prev_code_close_price[code] = close_price
                        code_money[code] = code_money[code]
                        continue

                    if rebalance:
                        # 重新按固定比例调仓
                        pct = self.percent_list[i]
                        code_money[code] = total_money * pct
                    else:
                        if code in code_money:
                            # 计算当日收益率
                            yield_rate = (close_price - prev_close_price) / prev_close_price
                            # 更新持仓价值
                            code_money[code] = code_money[code] * (1 + yield_rate)
                        else:
                            code_money[code] = code_money[i]
                    prev_code_close_price[code] = close_price
                else:
                    # 若当天无数据，保持前一天的持仓价值不变
                    if code in code_money:
                        code_money[code] = code_money[code]
                    else:
                        code_money[code] = code_money[i]
                code_yield_rate[code] = (code_money[code] - self.init_money * self.percent_list[i]) / (self.init_money * self.percent_list[i]) * 100.0
                
                # 更新仓位
                percent_code[code] = code_money[code] / total_money * 100.0
            
            # 计算当天的总市值
            total_money = sum(code_money.values())
            date_money[date_str] = total_money
            date_yield_rate[date_str] = (total_money - self.init_money) / self.init_money * 100.0


            # 每月定投1w元，补仓策略为从盈利最少的仓位开始进行加仓，直到仓位达到预设比例和资金用完为止
            # if date.day == 1:
            #     invest_amount = 10000.0
            #     while invest_amount > 0:
            #         # 计算各仓位的当前比例
            #         current_total = sum(code_money.values())
            #         current_pcts = {code: code_money[code] / current_total for code in self.code_list}
            #         # 找到盈利最少的仓位
            #         min_yield_code = min(self.code_list, key=lambda c: code_yield_rate[c])
            #         target_pct = self.percent_list[self.code_list.index(min_yield_code)]
            #         if current_pcts[min_yield_code] < target_pct:
            #             # 计算需要补仓的金额
            #             needed_amount = (target_pct * current_total) - code_money[min_yield_code]
            #             add_amount = min(needed_amount, invest_amount)
            #             code_money[min_yield_code] += add_amount
            #             invest_amount -= add_amount
            #         else:
            #             # 若该仓位已达目标比例，则跳出循环
            #             break

            '''
            调仓策略，每一天重新计算code所占总资金的比例，并按比例分配资金
            若code在设定的占比基础上超过10%，则减少该code的资金占比，反之增加该code的资金占比
            将超出部分完全卖出，若不足部分则从其他code中按比例买入
            '''
            # adjustment_needed = False
            # for code in self.code_list:
            #     pct = code_money[code] / total_money
            #     target_pct = self.percent_list[self.code_list.index(code)]
            #     if pct > target_pct + 0.1 or pct < target_pct - 0.1:
            #         # 重新分配
            #         adjustment_needed = True
            #         break

            # if adjustment_needed:
            #     print(f"调仓日期: {date_str}，总市值: {total_money:.2f}")
            #     for i, code in enumerate(self.code_list):
            #         target_pct = self.percent_list[i]
            #         code_money[code] = total_money * target_pct

        print("多元化投资策略运行完成，总收益率: {:.2f}%".format(date_yield_rate[date_str]))
        for percent_code in percent_code.items():
            print("代码: {}, 当前仓位比例: {:.2f}%".format(percent_code[0], percent_code[1]))   

        # 使用plot，画出每个code的资金变化曲线以及总的资金变化曲线
        # result_df_code = pd.DataFrame()
        # for code in self.code_list:
        #     code_values = []
        #     for date in pd.date_range(start=start_date, end=end_date, freq='D'):
        #         date_str = date.strftime('%Y-%m-%d')
        #         if date_str in date_money:
        #             code_values.append(code_money[code])
        #         else:
        #             code_values.append(np.nan)
        #     result_df_code[code] = code_values
        # result_df_code['date'] = pd.date_range(start=start_date, end=end_date, freq='D')
        # result_df_code.set_index('date', inplace=True)
        # result_df_code.plot(title='Individual Code Portfolio Value Over Time', ylabel='Money', xlabel='Date')
        
        # result_df = pd.DataFrame(list(date_money.items()), columns=['date', 'total_money'])
        # result_df['date'] = pd.to_datetime(result_df['date'])
        # result_df.set_index('date', inplace=True)
        # result_df.plot(title='Total Portfolio Value Over Time', ylabel='Total Money', xlabel='Date')

        # 画出收益率曲线
        result_df_yield = pd.DataFrame(list(date_yield_rate.items()), columns=['date', 'yield_rate'])
        result_df_yield['date'] = pd.to_datetime(result_df_yield['date'])
        result_df_yield.set_index('date', inplace=True)
        plt.figure(figsize=(12, 6))
        plt.plot(result_df_yield.index, result_df_yield['yield_rate'], label='Yield Rate (%)', color='blue')
        plt.title('Portfolio Yield Rate Over Time')
        plt.xlabel('Date')
        plt.ylabel('Yield Rate (%)')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig('./diversification.png', dpi=800)
        # plt.show()

            

