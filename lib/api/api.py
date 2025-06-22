import requests
import pandas as pd
try:
    import tushare as ts
except:
    pass

import qstock as qs

import time
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_fixed

MAX_RETRY = 5

class API:
    def __init__(self, token):
        self.token = token

        # 设置 Token
        ts.set_token(self.token)

        # 初始化 Pro 接口
        self.pro = ts.pro_api()

        self.INTERVAL  = 3
    
    def get_all_stock_codes(self):
        """ 获取沪深A股所有股票代码, tushare """
        # 获取实时股票数据（例如：贵州茅台，股票代码 600519.SH）
        df = self.pro.stock_basic(
            exchange='', 
            list_status='L',
            fields='ts_code,symbol,name,area,industry,list_date,is_st')
        
        return df
    
    @retry(stop=stop_after_attempt(MAX_RETRY), wait=wait_fixed(2))
    def get_real_time_stock_codes(self, ts_code):
        """安全获取实时数据（自动重试）"""
        df = ts.get_realtime_quotes(ts_code.split('.')[0])  # 需要基础积分
        return df[['code','name','price','bid','ask','volume','time']]
    
    def get_today_daily_stock_codes(self, ts_code):
        """获取当日日线数据（收盘后更新）"""
        today = datetime.now().strftime('%Y%m%d')
        return self.pro.daily(ts_code=ts_code, trade_date=today)
    
    def get_today_daily_fund_codes(self, ts_code):
        today = datetime.now().strftime('%Y%m%d')
        return self.pro.fund_daily(ts_code=ts_code, trade_date=today)

    def get_history_daily_fund_codes(self, code_list, start_date=None, end_date=None, freq='d', fqt=1):
        return qs.get_data(code_list=code_list, start=start_date, end=end_date, freq=freq, fqt=fqt)

    def sleep(self):
        time.sleep(self.INTERVAL)