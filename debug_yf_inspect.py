import yfinance as yf
import pandas as pd

tickers = ['AAPL', 'MSFT', 'GOOGL']
raw = yf.download(tickers, start='2020-01-01', progress=False)
print('raw columns type:', type(raw.columns))
print('raw columns nlevels:', raw.columns.nlevels)
print('raw columns sample:', list(raw.columns[:10]))
print('raw head:')
print(raw.head(3))
if isinstance(raw.columns, pd.MultiIndex):
    print('level 0 unique:', raw.columns.get_level_values(0).unique())
    print('level 1 unique:', raw.columns.get_level_values(1).unique())
    if 'Adj Close' in raw.columns.get_level_values(1):
        data = raw.xs('Adj Close', axis=1, level=1)
        print('data columns after xs:', list(data.columns))
        print(data.head(3))
