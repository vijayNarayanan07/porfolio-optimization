import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

print("="*70)
print("VALUE AT RISK (VaR) & RISK ANALYTICS")
print("="*70)

# Load simulation results
print("\n1. Loading simulation results...")
prices = np.load('simulated_prices.npy')
data = np.load('monte_carlo_params.npz', allow_pickle=True)
current_prices = data['current_prices']
assets = data['assets'].tolist()

print(f"   ✓ Loaded {prices.shape[1]:,} price paths for {len(assets)} assets")

# Extract final prices and calculate returns
print("\n2. Calculating portfolio metrics...")
final_prices = prices[-1, :, :]  # Shape: (1000, 3)

# Calculate percentage returns
returns_pct = ((final_prices - current_prices) / current_prices) * 100

print(f"\n3. Individual Asset Risk Metrics (1-Year Horizon):")
print("="*70)

var_results = {}

for asset_idx, asset_name in enumerate(assets):
    asset_returns = returns_pct[:, asset_idx]
    asset_final_prices = final_prices[:, asset_idx]
    
    # VaR at different confidence levels
    var_95 = np.percentile(asset_returns, 5)  # 5th percentile = 95% confidence
    var_99 = np.percentile(asset_returns, 1)  # 1st percentile = 99% confidence
    
    # Expected Shortfall (CVaR) - average of worst 5%
    cvar_95 = asset_returns[asset_returns <= var_95].mean()
    cvar_99 = asset_returns[asset_returns <= var_99].mean()
    
    # Price-based metrics
    price_var_95 = np.percentile(asset_final_prices, 5)
    price_var_99 = np.percentile(asset_final_prices, 1)
    
    var_results[asset_name] = {
        'var_95': var_95,
        'var_99': var_99,
        'cvar_95': cvar_95,
        'cvar_99': cvar_99,
        'price_var_95': price_var_95,
        'price_var_99': price_var_99,
        'mean_return': asset_returns.mean(),
        'median_return': np.median(asset_returns),
        'std_return': asset_returns.std(),
        'min_return': asset_returns.min(),
        'max_return': asset_returns.max()
    }
    
    print(f"\n{asset_name.upper()}")
    print("-" * 70)
    print(f"Current Price:              ${current_prices[asset_idx]:>12,.2f}")
    print(f"\nRETURN STATISTICS (%):")
    print(f"  Mean Return:              {asset_returns.mean():>12,.2f}%")
    print(f"  Median Return:            {np.median(asset_returns):>12,.2f}%")
    print(f"  Std Deviation:            {asset_returns.std():>12,.2f}%")
    print(f"  Min Return:               {asset_returns.min():>12,.2f}%")
    print(f"  Max Return:               {asset_returns.max():>12,.2f}%")
    
    print(f"\nVALUE AT RISK (95% Confidence - Worst 5% Outcome):")
    print(f"  VaR (Return):             {var_95:>12,.2f}%")
    print(f"  Implied Price:            ${price_var_95:>12,.2f}")
    print(f"  Maximum Loss:             ${current_prices[asset_idx] - price_var_95:>12,.2f}")
    
    print(f"\nVALUE AT RISK (99% Confidence - Worst 1% Outcome):")
    print(f"  VaR (Return):             {var_99:>12,.2f}%")
    print(f"  Implied Price:            ${price_var_99:>12,.2f}")
    print(f"  Maximum Loss:             ${current_prices[asset_idx] - price_var_99:>12,.2f}")
    
    print(f"\nCONDITIONAL VALUE AT RISK (CVaR - Avg of worst outcomes):")
    print(f"  CVaR 95% (Return):        {cvar_95:>12,.2f}%")
    print(f"  CVaR 99% (Return):        {cvar_99:>12,.2f}%")

# Portfolio Analysis
print("\n\n4. Portfolio Analysis (Equal Weight: 33.3% each):")
print("="*70)

# Assume equal weight portfolio
weights = np.array([1/3, 1/3, 1/3])
portfolio_returns = (returns_pct * weights).sum(axis=1)

portfolio_var_95 = np.percentile(portfolio_returns, 5)
portfolio_var_99 = np.percentile(portfolio_returns, 1)
portfolio_cvar_95 = portfolio_returns[portfolio_returns <= portfolio_var_95].mean()
portfolio_cvar_99 = portfolio_returns[portfolio_returns <= portfolio_var_99].mean()

print(f"\nPortfolio Composition: 33.3% Nifty50, 33.3% Gold, 33.3% Bitcoin")
print(f"\nPORTFOLIO RETURN STATISTICS (%):")
print(f"  Mean Return:              {portfolio_returns.mean():>12,.2f}%")
print(f"  Median Return:            {np.median(portfolio_returns):>12,.2f}%")
print(f"  Std Deviation:            {portfolio_returns.std():>12,.2f}%")
print(f"  Min Return:               {portfolio_returns.min():>12,.2f}%")
print(f"  Max Return:               {portfolio_returns.max():>12,.2f}%")

print(f"\nPORTFOLIO VaR (95% Confidence):")
print(f"  VaR (Return):             {portfolio_var_95:>12,.2f}%")

print(f"\nPORTFOLIO VaR (99% Confidence):")
print(f"  VaR (Return):             {portfolio_var_99:>12,.2f}%")

print(f"\nPORTFOLIO CVaR (Expected loss in worst 5%):")
print(f"  CVaR 95% (Return):        {portfolio_cvar_95:>12,.2f}%")

print(f"\nPORTFOLIO CVaR (Expected loss in worst 1%):")
print(f"  CVaR 99% (Return):        {portfolio_cvar_99:>12,.2f}%")

# Visualization
print("\n\n5. Creating risk metric visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Return distributions with VaR lines
ax = axes[0, 0]
for asset_idx, asset_name in enumerate(assets):
    asset_returns = returns_pct[:, asset_idx]
    ax.hist(asset_returns, bins=40, alpha=0.5, label=asset_name, edgecolor='black')
    var_95 = var_results[asset_name]['var_95']
    ax.axvline(var_95, linestyle='--', linewidth=2, label=f'{asset_name} VaR 95%')

ax.set_xlabel('Return (%)', fontsize=11)
ax.set_ylabel('Frequency', fontsize=11)
ax.set_title('Return Distributions with 95% VaR Lines', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis='y')

# Plot 2: Portfolio return distribution
ax = axes[0, 1]
ax.hist(portfolio_returns, bins=50, color='purple', alpha=0.7, edgecolor='black')
ax.axvline(portfolio_var_95, color='red', linestyle='--', linewidth=2.5, label=f'VaR 95%: {portfolio_var_95:.2f}%')
ax.axvline(portfolio_var_99, color='darkred', linestyle='--', linewidth=2.5, label=f'VaR 99%: {portfolio_var_99:.2f}%')
ax.axvline(portfolio_returns.mean(), color='green', linestyle='-', linewidth=2, label=f'Mean: {portfolio_returns.mean():.2f}%')
ax.set_xlabel('Return (%)', fontsize=11)
ax.set_ylabel('Frequency', fontsize=11)
ax.set_title('Portfolio Return Distribution (Equal Weight)', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis='y')

# Plot 3: VaR comparison
ax = axes[1, 0]
asset_names = list(var_results.keys())
var_95_values = [var_results[a]['var_95'] for a in asset_names]
var_99_values = [var_results[a]['var_99'] for a in asset_names]

x = np.arange(len(asset_names))
width = 0.35
ax.bar(x - width/2, var_95_values, width, label='VaR 95%', color='orange', edgecolor='black')
ax.bar(x + width/2, var_99_values, width, label='VaR 99%', color='red', edgecolor='black')
ax.axhline(portfolio_var_95, color='purple', linestyle='--', linewidth=2, label=f'Portfolio VaR 95%: {portfolio_var_95:.2f}%')
ax.axhline(0, color='black', linestyle='-', linewidth=0.8)
ax.set_ylabel('VaR (%)', fontsize=11)
ax.set_title('Value at Risk Comparison Across Assets', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(asset_names)
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis='y')

# Plot 4: Drawdown Risk (from current price)
ax = axes[1, 1]
asset_names_list = list(var_results.keys())
max_loss_95 = [current_prices[i] - var_results[asset_names_list[i]]['price_var_95'] 
               for i in range(len(assets))]
max_loss_99 = [current_prices[i] - var_results[asset_names_list[i]]['price_var_99'] 
               for i in range(len(assets))]

x = np.arange(len(asset_names_list))
width = 0.35
ax.bar(x - width/2, max_loss_95, width, label='Max Loss 95% Conf', color='orange', edgecolor='black')
ax.bar(x + width/2, max_loss_99, width, label='Max Loss 99% Conf', color='red', edgecolor='black')
ax.set_ylabel('Maximum Loss ($)', fontsize=11)
ax.set_title('Absolute Dollar Drawdown Risk', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(asset_names_list)
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis='y')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

plt.tight_layout()
plt.savefig('var_analysis.png', dpi=150, bbox_inches='tight')
print("   ✓ VaR analysis visualization saved to 'var_analysis.png'")

# Save results to CSV
var_df = pd.DataFrame(var_results).T
var_df.to_csv('var_results.csv')
print("   ✓ VaR results saved to 'var_results.csv'")

print("\n" + "="*70)
print("STEP 5 COMPLETE - Risk metrics calculated successfully!")
print("="*70)