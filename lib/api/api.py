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

    def get_codes(self, market):
        """
        获取某市场交易标的代码和名称
        market表示行情名称或列表，默认沪深A股
        '沪深京A':沪深京A股市场; '沪深A':沪深A股市场;'沪A':沪市A股市场
        '深A':深市A股市场;北A :北证A股市场;'可转债':沪深可转债市场;
        '期货':期货市场;'创业板':创业板市场行情;'美股':美股市场;
        '港股':港股市场;'中概股':中国概念股市场;'新股':沪深新股市场;
        '科创板':科创板市场;'沪股通' 沪股通市场;'深股通':深股通市场;
        '行业板块':行业板块市场;'概念板块':概念板块市场;
        '沪深指数':沪深系列指数市场;'上证指数':上证系列指数市场
        '深证指数':深证系列指数市场;'ETF' ETF基金市场;'LOF' LOF 基金市场
        """
        return qs.get_code(market=market)

    def get_realtime_stock_codes(self, market):
        '''获取指定市场所有标的或单个或多个证券最新行情指标
        market表示行情名称或列表，默认沪深A股
        '沪深京A':沪深京A股市场行情; '沪深A':沪深A股市场行情;'沪A':沪市A股市场行情
        '深A':深市A股市场行情;北A :北证A股市场行情;'可转债':沪深可转债市场行情;
        '期货':期货市场行情;'创业板':创业板市场行情;'美股':美股市场行情;
        '港股':港股市场行情;'中概股':中国概念股市场行情;'新股':沪深新股市场行情;
        '科创板':科创板市场行情;'沪股通' 沪股通市场行情;'深股通':深股通市场行情;
        '行业板块':行业板块市场行情;'概念板块':概念板块市场行情;
        '沪深指数':沪深系列指数市场行情;'上证指数':上证系列指数市场行情
        '深证指数':深证系列指数市场行情;'ETF' ETF基金市场行情;'LOF' LOF 基金市场行情
        code:输入单个或多个证券的list，不输入参数，默认返回某市场实时指标
        如code='中国平安'，或code='000001'，或code=['中国平安','晓程科技','东方财富']
        '''
        return qs.realtime_data(market=market)

    def get_daily_intraday_data(self, code):
        """
        code可以为股票、期货、债券代码简称或代码，如晓程科技或300139
        也可以是多个股票或期货或债券的list,如['300139','西部建设','云南铜业']
        返回股票、期货、债券的最新交易日成交情况
        """
        return qs.intraday_data(code)
    
    def get_data(self, code, start=None, end=None, freq='d', fqt=1):
        '''code_list输入股票list列表
        如code_list=['中国平安','贵州茅台','工业富联']
        返回多只股票多期时间的面板数据
        '''
        return qs.get_data(code_list=code, start=start, end=end, freq=freq, fqt=fqt)
    
    def get_stock_billboard(self, start=None, end=None):
        '''龙虎榜详情数据'''
        return qs.stock_billboard(start=start, end=end)
    
    def get_sz50_list(self):
        """
        获取指数成分股信息
        code : 指数名称或者指数代码
        """
        return qs.index_member('sz50')

    def get_hs300_list(self):
        return qs.index_member('hs300')
    
    def get_industry_list(self, industry_type='sw_l1'):
        '''
        获取同花顺概念或行业板块名称
        flag='概念板块' or '行业板块'
        '''
        return qs.ths_index_name(industry_type)
    
    def get_industry_member(self, industry_type=None):
        '''
        获取同花顺概念或行业板块成份股
        code:输入板块行业或概念代码或简称
        '''
        return qs.ths_index_member(industry_type)
    
    def get_industry_data(self, industry_type=None):
        '''
        获取同花顺概念或行业板块指数行情数据
        code:输入板块行业或概念代码或简称
        '''
        return qs.ths_index_data(industry_type)

    def get_intraday_money(self, code):
        """
        获取单只股票最新交易日的日内分钟级单子流入流出数据
        code : 股票、债券代码
        """
        return qs.intraday_money(code)

    def get_history_money(self, code):
        """
        获取单支股票、债券的历史单子流入流出数据
        code : 股票、债券代码
        """
        return qs.hist_money(code)

    def get_n_days_money(self, code, ndays=[3, 5, 10, 20]):
        '''stock可以为股票简称或代码，如晓程科技或300139
        ndays为时间周期，如3日、5日、10日等
        '''
        return qs.stock_money(code, ndays=ndays)

    def get_industry_money(self, industry_type, n = None):
        '''
        获取同花顺个股、行业、概念资金流数据
        flag:'个股','概念','行业'
        n=1,3,5,10,20分别表示n日排行
        '''
        return qs.ths_money(industry_type, n=n)

    def get_north_money(self, flag=None, n=1):
        '''flag=None，默认返回北上资金总体每日净流入数据
        flag='行业',代表北向资金增持行业板块排行
        flag='概念',代表北向资金增持概念板块排行
        flag='个股',代表北向资金增持个股情况
        n:  代表n日排名，n可选1、3、5、10、‘M’，‘Q','Y'
        即 {'1':"今日", '3':"3日",'5':"5日", '10':"10日",'M':"月", 'Q':"季", 'Y':"年"}
        '''
        return qs.north_money(flag=flag, n=n)


    def get_stock_holder_top10(self, code, n=2):
        """
        获取沪深市场指定股票前十大股东信息
        code : 股票代码
        n :最新 n个季度前10大流通股东公开信息
        """
        return qs.stock_holder_top10(code, n=n)

    def get_stock_holder_num(self, date=None):
        """
        获取沪深A股市场公开的股东数目变化情况
        date : 默认最新的报告期,
        指定某季度如'2022-03-31','2022-06-30','2022-09-30','2022-12-31'
        """
        return qs.stock_holder_num(date=date)

    def get_stock_holder_change(self):
        """
        获取大股东增减持变动明细
        """
        return qs.stock_holder_change()

    def get_institute_hold(self, quarter=None):
        """
        获取机构持股明细
        """
        return qs.institute_hold(quarter=quarter)
    
    def get_main_business(self, code):
        """
        获取公司主营业务构成
        http://f10.emoney.cn/f10/zygc/1000001
        code: 股票代码或股票简称
        """
        return qs.main_business(code)

    def get_financial_statement(self, flag=None, date=None):
        '''flag:报表类型,默认输出业绩报表，注意flag或date输出也默认输出业绩报表
        '业绩报表'或'yjbb'：返回年报季报财务指标
        '业绩快报'或'yjkb'：返回市场最新业绩快报
        '业绩预告'或'yjyg'：返回市场最新业绩预告
        '资产负债表'或'zcfz'：返回最新资产负债指标
        '利润表'或'lrb'：返回最新利润表指标
        '现金流量表'或'xjll'：返回最新现金流量表指标
        date:报表日期，如‘20220630’，‘20220331’，默认当前最新季报（或半年报或年报）
        '''
        return qs.financial_statement(flag=flag, date=date)

    def get_stock_basics(self, code_list):
        '''code_list:代码或简称，可以输入单只或多只个股的list
        如：code_list='中国平安'
        code_list=['晓程科技','中国平安','西部建设']
        返回：代码、名称、净利润、总市值、流通市值、所处行业、市盈率、市净率、ROE、毛利率和净利率指标
        '''
        return qs.stock_basics(code_list)

    def get_stock_indicator(self, code):
        """
        获取个股历史报告期所有财务分析指标
        https://money.finance.sina.com.cn/corp/go.php/vFD_FinancialGuideLine/stockid/600004/ctrl/2019/displaytype/4.phtml
        code: 股票代码或简称
        """
        return qs.stock_indicator(code)

    def get_eps_forecast(self):
        """
        获取沪深A股市场盈利预测数据，无法使用
        """
        return qs.eps_forecast()
    
    def get_wencai(self, conds):
        return qs.wencai(conds)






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