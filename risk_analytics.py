import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the historical prices
print("Loading historical price data...")
price_data = pd.read_csv('historical_prices.csv', index_col='Date', parse_dates=True)
print(f"Loaded data shape: {price_data.shape}")
print(f"\nMissing values before cleaning:\n{price_data.isnull().sum()}\n")

# Drop rows with NaN values (keep only complete records)
price_data_clean = price_data.dropna()
print(f"Data shape after removing NaN: {price_data_clean.shape}")
print(f"Date range: {price_data_clean.index[0].date()} to {price_data_clean.index[-1].date()}\n")

# Calculate daily log returns
print("Calculating daily log returns...")
returns = np.log(price_data_clean / price_data_clean.shift(1))
returns = returns.dropna()  # Remove the first NaN from shift
print(f"Returns shape: {returns.shape}")
print(f"\nFirst few returns:\n{returns.head()}\n")

# Calculate annualized volatility (std * sqrt(252) for trading days)
print("="*60)
print("VOLATILITY ANALYSIS")
print("="*60)
daily_volatility = returns.std()
annual_volatility = daily_volatility * np.sqrt(252)

for asset in returns.columns:
    print(f"{asset:15} | Daily Vol: {daily_volatility[asset]:.4f} | Annual Vol: {annual_volatility[asset]:.4f}")

# Calculate correlation matrix
print("\n" + "="*60)
print("CORRELATION MATRIX")
print("="*60)
correlation_matrix = returns.corr()
print(correlation_matrix)

# Save results for next steps
returns.to_csv('daily_returns.csv')
correlation_matrix.to_csv('correlation_matrix.csv')

print("\n✓ Daily returns saved to 'daily_returns.csv'")
print("✓ Correlation matrix saved to 'correlation_matrix.csv'")

# Visualization (optional but helpful)
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print("\nDaily Returns Statistics:")
print(returns.describe())

# Create a simple visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for idx, asset in enumerate(returns.columns):
    axes[idx].hist(returns[asset], bins=50, edgecolor='black', alpha=0.7)
    axes[idx].set_title(f'{asset} Daily Returns Distribution')
    axes[idx].set_xlabel('Returns')
    axes[idx].set_ylabel('Frequency')
    axes[idx].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('returns_distribution.png', dpi=100)
print("\n✓ Visualization saved to 'returns_distribution.png'")