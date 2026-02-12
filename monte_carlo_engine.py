import pandas as pd
import numpy as np
from scipy.linalg import cholesky
import matplotlib.pyplot as plt

print("="*70)
print("MONTE CARLO ENGINE - GBM SIMULATION SETUP")
print("="*70)

# Load data
print("\n1. Loading historical data...")
price_data = pd.read_csv('historical_prices.csv', index_col='Date', parse_dates=True)
price_data_clean = price_data.dropna()
returns = np.log(price_data_clean / price_data_clean.shift(1)).dropna()
correlation_matrix = pd.read_csv('correlation_matrix.csv', index_col=0)

print(f"   ✓ Loaded {len(returns)} trading days of data")

# Get current prices (last available prices)
current_prices = price_data_clean.iloc[-1].values
assets = price_data_clean.columns.tolist()
print(f"\n2. Current Prices:")
for asset, price in zip(assets, current_prices):
    print(f"   {asset:15} : ${price:,.2f}")

# Calculate GBM parameters
print(f"\n3. Calculating GBM Parameters...")
mu = returns.mean() * 252  # Annualized drift
sigma = returns.std() * np.sqrt(252)  # Annualized volatility

for asset in assets:
    print(f"   {asset:15} | Drift (μ): {mu[asset]:.4f} | Volatility (σ): {sigma[asset]:.4f}")

# Cholesky Decomposition
print(f"\n4. Cholesky Decomposition of Correlation Matrix...")
print(f"\n   Original Correlation Matrix:\n{correlation_matrix.values}\n")

# Convert to numpy for Cholesky
corr_matrix = correlation_matrix.values
L = cholesky(corr_matrix, lower=True)

print(f"   Cholesky Matrix (Lower Triangular):")
print(f"{L}\n")

print(f"   ✓ Decomposition successful!")
print(f"   ✓ This matrix will be used to correlate random shocks across assets")

# Verify reconstruction
reconstructed = L @ L.T
print(f"\n   Verification (L × L^T = Original):")
print(f"   Max difference: {np.max(np.abs(reconstructed - corr_matrix)):.2e}")

# Monte Carlo Configuration
print(f"\n5. Monte Carlo Configuration...")
n_simulations = 1000
n_days = 252  # 1 trading year ahead
dt = 1 / 252  # Daily time step

print(f"   Number of simulations: {n_simulations:,}")
print(f"   Time horizon: {n_days} trading days (1 year)")
print(f"   Time step (dt): {dt:.6f}")
print(f"   Random variables per simulation: {n_simulations * n_days * len(assets):,}")

# Save parameters for next step
params = {
    'current_prices': current_prices,
    'mu': mu.values,
    'sigma': sigma.values,
    'assets': assets,
    'n_simulations': n_simulations,
    'n_days': n_days,
    'dt': dt
}

np.savez('monte_carlo_params.npz', 
         current_prices=current_prices,
         mu=mu.values,
         sigma=sigma.values,
         L=L,
         assets=np.array(assets, dtype=object))

print(f"\n   ✓ Parameters saved to 'monte_carlo_params.npz'")

print("\n" + "="*70)
print("STEP 3 COMPLETE - Ready for price path simulation!")
print("="*70)