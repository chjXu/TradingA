import sys
sys.path.append("/workspace/sock_a/")

from datetime import datetime
import time
from lib.api import API
from lib.visualization.visualization import Vis
from lib.core import MomentumStrategy, Diversification

from qstock import plot

from IPython import embed

token = '175338f267bdedf2c19e06725d922225642aaa431131bef77b9f5c71'
api = API(token)
vis = Vis()


def main():
    # 查询基金信息
    try:
        # 获取沪深主板所有股票
        # df = api.get_realtime_stock_codes(market='沪深A') 
        # df = api.get_realtime_stock_codes(market='行业板块')
        # df = api.get_realtime_stock_codes(market='ETF')
        # print(df)

        # 获取日内交易数据
        # df = api.get_daily_intraday_data(code=['长江电力','银行ETF'])
        # print(df)

        # 获取历史交易数据
        # df = api.get_data(code=['长江电力'], start='20250729', end='20250829', freq='d', fqt=1)
        # print(df)

        # 获取龙虎榜数据
        # df = api.get_stock_billboard(start='20250828', end='20250829')
        # print(df)

        # 上证50成分股
        # df = api.get_sz50_list()
        # print(df)

        # 沪深300成分股
        # df = api.get_hs300_list()
        # print(df)

        # 获取行业板块名称
        # df=api.get_industry_list('行业')
        # print(df)

        # 获取行业板块成分股
        # df=api.get_industry_member('半导体及元件')
        # print(df)

        # 获取行业板块行情数据
        # df=api.get_industry_data('半导体及元件')
        # print(df)

        # 获取日内资金流入流出数据
        # df = api.get_intraday_money('长江电力')
        # print(df)

        # 获取历史资金流入流出数据
        # df = api.get_history_money('长江电力')
        # print(df)

        # 获取多日资金流入流出数据
        # df = api.get_n_days_money('长江电力')
        # print(df)

        # 获取行业资金流入流出数据
        # df = api.get_industry_money('行业', n=5)
        # print(df)

        # 获取北上资金
        # df = api.get_north_money('行业', n=5)
        # print(df)

        # 获取10大流通股东
        # df = api.get_stock_holder_top10('长江电力', n=2)
        # print(df)

        # 个股股东数量
        # df = api.get_stock_holder_num()
        # print(df)

        # 大股东增减
        # df = api.get_stock_holder_change()
        # print(df)

        # 机构持股,2025年第3季度
        # df = api.get_institute_hold('20243')
        # print(df)

        # 主营业务
        # df = api.get_main_business('长江电力')
        # print(df)

        # 财务
        # df = api.get_financial_statement('yjkb')
        # print(df)

        # 基本财务指标
        # df = api.get_stock_basics(['长江电力'])
        # print(df)

        # 个股详细财务指标
        # df = api.get_stock_indicator('长江电力')
        # print(df)

        # 每股收益预测
        # df = api.get_eps_forecast()
        # print(df)

        # 可视化
        # df = api.get_data('长江电力', start='20250101', end='20250829')
        # plot.kline(df, notebook=False)
        # plot.HA_kline(df)


        # 财务指标条件选股
        # codes = api.get_codes('沪深A')
        # basics_df = api.get_stock_basics(codes)
        # c1=basics_df['净利润']>3e7
        # c2=basics_df['流通市值']>1e10
        # c3=(0<basics_df['市盈率(动)'])&(basics_df['市盈率(动)']<30)
        # c4=basics_df['ROE']>20
        # c5=basics_df['毛利率']>20
        # c6=basics_df['净利率']>15
        # c7=basics_df['市净率']<10
        # c=c1&c2&c3&c4&c5&c6&c7
        # basics_res=basics_df[c]
        # basics_res.sort_values(by='净利率', ascending=False, inplace=True)
        # print(basics_res)

        # df = api.get_wencai('100日新高, 非ST, 非*ST, 沪深A, 上市时间超过250天')
        # df = df[['代码','名称','最新价','涨跌幅','技术形态','买入信号inter']]
        # print(df)

        # mon = MomentumStrategy(code_list=['创业板ETF','纳指科技ETF','黄金ETF', '恒生科技ETF'], days=20, api=api)
        # mon.run()
        # mon.backtest(initial_cash=100000, start_date='20250101', end_date='20250929')


        # ['红利低波ETF', '标普500ETF', '黄金ETF'，'纳斯达克100ETF'， '纳指科技ETF', '标普科技ETF'， '恒生科技ETF'， '创业板ETF'， '沪深300ETF'， '银行ETF']
        diver = Diversification(
            code_list=['纳斯达克100ETF', '纳指科技ETF', '标普500ETF', '标普生物科技ETF', '黄金ETF基金'],
            percent_list=[0.20, 0.20, 0.20, 0.20, 0.20],
            init_money=200000.0,
            cycle='yearly',
            api=api
        )
        diver.run(start_date='20200101', end_date='20251130')

    except Exception as e:
        print(f"严重错误: {str(e)}，等待30秒后重试")
        time.sleep(30)

if __name__=='__main__':
    main()