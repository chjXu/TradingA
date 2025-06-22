import os
from qstock import plot
import matplotlib.pyplot as plt



class StockVis:
    def __init__(self):
        super(StockVis).__init__()
        self.fig = plt.figure(figsize=(12, 8))

        self.mean_line = dict()

    def updateMeanLine(self, df):
        self.mean_line['MA5'] = df['close'].rolling(window=5).mean()
        self.mean_line['MA10'] = df['close'].rolling(window=10).mean()
        self.mean_line['MA20'] = df['close'].rolling(window=20).mean()
    
    def drawMeanLine(self, df):
        self.updateMeanLine(df)

        plt.plot(self.mean_line['MA5'], label='MA5', c='black')
        plt.plot(self.mean_line['MA10'], label='MA10', c='darkorange')
        plt.plot(self.mean_line['MA20'], label='MA20', c='r')

    def drawKLine(self, df):
        return plot.kline(df, notebook=False)

    def drawHAKLine(self, df, save=False, path=None):
        return plot.HA_kline(df)

    def saveImage(self, path):
        plt.tight_layout()
        plt.savefig(os.path.join(path, 'output.png'))