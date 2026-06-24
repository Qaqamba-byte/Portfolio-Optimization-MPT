import yfinance as yf

data = yf.download("AAPL", start="2023-01-01", end="2024-01-01")

data["Returns"] = data["Close"].pct_change()

print(data[["Close", "Returns"]].head(10))