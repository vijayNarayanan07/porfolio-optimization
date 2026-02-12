import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("="*70)
print("MONTE CARLO PRICE PATH SIMULATION")
print("="*70)

# Load parameters
print("\n1. Loading Monte Carlo parameters...")
data = np.load('monte_carlo_params.npz', allow_pickle=True)
current_prices = data['current_prices']
mu = data['mu']
sigma = data['sigma']
L = data['L']
assets = data['assets'].tolist()

# Load correlation matrix for reference
correlation_matrix = pd.read_csv('correlation_matrix.csv', index_col=0)

print(f"   ✓ Loaded parameters for {len(assets)} assets")

# Monte Carlo Configuration
n_simulations = 1000
n_days = 252
dt = 1/252

print(f"\n2. Monte Carlo Configuration:")
print(f"   Simulations: {n_simulations:,}")
print(f"   Trading days: {n_days}")
print(f"   Time step: {dt:.6f}")

# Initialize price matrix
# Shape: (n_days, n_simulations, n_assets)
prices = np.zeros((n_days + 1, n_simulations, len(assets)))

# Set initial prices
prices[0, :, :] = current_prices

print(f"\n3. Running Monte Carlo Simulation...")
print(f"   Generating {n_simulations * n_days * len(assets):,} random variables...")

# Set random seed for reproducibility
np.random.seed(42)

# Generate correlated random shocks
# Shape: (n_days, n_simulations, n_assets)
Z = np.random.standard_normal((n_days, n_simulations, len(assets)))

# Apply Cholesky decomposition to correlate shocks across assets
# For each time step and simulation, correlate the 3 random variables
Z_correlated = np.zeros_like(Z)
for t in range(n_days):
    for sim in range(n_simulations):
        # L @ Z[t, sim, :] creates correlated shocks
        Z_correlated[t, sim, :] = L @ Z[t, sim, :]

print(f"   ✓ Correlated random shocks generated")

# Simulate prices using GBM: dS = μS·dt + σS·dW
print(f"   ✓ Simulating price paths...")

for t in range(1, n_days + 1):
    # Vectorized GBM update for all simulations at once
    drift_term = mu * dt
    diffusion_term = sigma * np.sqrt(dt) * Z_correlated[t-1, :, :]
    
    # S_t = S_{t-1} * exp(drift + diffusion)
    prices[t, :, :] = prices[t-1, :, :] * np.exp(drift_term + diffusion_term)

print(f"   ✓ Simulation complete!")

print(f"\n4. Simulation Results Summary:")
print(f"   Final price shape: {prices.shape}")

# Calculate statistics for each asset
for asset_idx, asset_name in enumerate(assets):
    final_prices = prices[-1, :, asset_idx]
    percentiles = np.percentile(final_prices, [5, 25, 50, 75, 95])
    
    print(f"\n   {asset_name}:")
    print(f"      Current:   ${current_prices[asset_idx]:,.2f}")
    print(f"      Mean (1Y): ${final_prices.mean():,.2f}")
    print(f"      Median:    ${percentiles[2]:,.2f}")
    print(f"      5th %ile:  ${percentiles[0]:,.2f}")
    print(f"      95th %ile: ${percentiles[4]:,.2f}")
    print(f"      Min:       ${final_prices.min():,.2f}")
    print(f"      Max:       ${final_prices.max():,.2f}")
    print(f"      Std Dev:   ${final_prices.std():,.2f}")

# Save simulation results
np.save('simulated_prices.npy', prices)
print(f"\n   ✓ Simulated prices saved to 'simulated_prices.npy'")

# Visualization: Plot sample paths
print(f"\n5. Creating visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for asset_idx, asset_name in enumerate(assets):
    ax = axes[asset_idx]
    
    # Plot 100 sample paths
    days = np.arange(n_days + 1)
    for sim in range(min(100, n_simulations)):
        ax.plot(days, prices[:, sim, asset_idx], alpha=0.1, color='blue', linewidth=0.5)
    
    # Plot mean and percentiles
    mean_path = prices[:, :, asset_idx].mean(axis=1)
    p5 = np.percentile(prices[:, :, asset_idx], 5, axis=1)
    p95 = np.percentile(prices[:, :, asset_idx], 95, axis=1)
    p50 = np.percentile(prices[:, :, asset_idx], 50, axis=1)
    
    ax.plot(days, mean_path, color='red', linewidth=2, label='Mean')
    ax.plot(days, p50, color='green', linewidth=2, label='Median', linestyle='--')
    ax.fill_between(days, p5, p95, alpha=0.2, color='orange', label='5th-95th %ile')
    ax.axhline(y=current_prices[asset_idx], color='black', linestyle=':', linewidth=2, label='Current')
    
    ax.set_title(f'{asset_name} - 1000 Simulated Price Paths (1 Year)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Trading Days')
    ax.set_ylabel('Price ($)')
    ax.legend(loc='best')
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

plt.tight_layout()
plt.savefig('monte_carlo_paths.png', dpi=150, bbox_inches='tight')
print(f"   ✓ Price paths visualization saved to 'monte_carlo_paths.png'")

# Visualization: Distribution of final prices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for asset_idx, asset_name in enumerate(assets):
    ax = axes[asset_idx]
    final_prices = prices[-1, :, asset_idx]
    
    ax.hist(final_prices, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    ax.axvline(current_prices[asset_idx], color='red', linestyle='--', linewidth=2, label='Current Price')
    ax.axvline(final_prices.mean(), color='green', linestyle='-', linewidth=2, label='Mean Predicted')
    ax.axvline(np.percentile(final_prices, 5), color='orange', linestyle=':', linewidth=2, label='5th %ile')
    ax.axvline(np.percentile(final_prices, 95), color='orange', linestyle=':', linewidth=2, label='95th %ile')
    
    ax.set_title(f'{asset_name} - Final Price Distribution (1 Year)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Price ($)')
    ax.set_ylabel('Frequency (out of 1000 simulations)')
    ax.legend(loc='best')
    ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('final_price_distribution.png', dpi=150, bbox_inches='tight')
print(f"   ✓ Final price distribution saved to 'final_price_distribution.png'")

print("\n" + "="*70)
print("STEP 4 COMPLETE - Price paths generated successfully!")
print("="*70)