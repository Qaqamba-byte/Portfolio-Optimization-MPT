import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

tickers = ["AAPL", "MSFT", "NVDA"]

data = yf.download(tickers, start="2023-01-01", end="2024-01-01")["Close"]

returns = data.pct_change().dropna()

mean_returns = returns.mean()
cov_matrix = returns.cov()

num_portfolios = 5000
results = np.zeros((3, num_portfolios))

np.random.seed(42)

for i in range(num_portfolios):
    weights = np.random.random(len(tickers))
    weights /= np.sum(weights)

    portfolio_return = np.sum(weights * mean_returns)

    portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

    results[0,i] = portfolio_return
    results[1,i] = portfolio_vol
    results[2,i] = portfolio_return / portfolio_vol

max_sharpe_idx = np.argmax(results[2])
best_return = results[0, max_sharpe_idx]
best_risk = results[1, max_sharpe_idx]

print("\nBest Portfolio:")
print("Return:", best_return)
print("Risk:", best_risk)
print("Sharpe Ratio:", results[2, max_sharpe_idx])

plt.figure(figsize=(10,6))
plt.scatter(results[1], results[0], c=results[2], cmap='viridis')
plt.colorbar(label='Sharpe Ratio')

plt.xlabel("Risk (Volatility)")
plt.ylabel("Return")
plt.title("Efficient Frontier - Portfolio Optimization")

plt.scatter(best_risk, best_return, c='red', s=200, marker='*', label='Best Portfolio')
plt.legend()
plt.savefig("efficient_frontier.png", dpi=300)
plt.show()
