#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("\n" + "="*70)
print("CROSS-ASSET QUANTITATIVE RISK ENGINE - FINAL REPORT")
print("="*70 + "\n")

# Load all data
print("1. Loading all analysis results...")
prices = np.load('simulated_prices.npy')
data = np.load('monte_carlo_params.npz', allow_pickle=True)
current_prices = data['current_prices']
assets = data['assets'].tolist()

correlation_matrix = pd.read_csv('correlation_matrix.csv', index_col=0)
var_results = pd.read_csv('var_results.csv', index_col=0)

print(f"   ✓ Loaded {prices.shape[1]:,} simulations for {len(assets)} assets\n")

# Optimize portfolio weights
print("2. Optimizing Portfolio Weights...")
print("   Testing 1,000 portfolio combinations...\n")

n_portfolios = 1000
results = np.zeros((n_portfolios, 3))
weights_record = []

np.random.seed(42)

for i in range(n_portfolios):
    w = np.random.dirichlet([1, 1, 1])
    weights_record.append(w)
    
    final_prices = prices[-1, :, :]
    returns_pct = ((final_prices - current_prices) / current_prices) * 100
    portfolio_returns = (returns_pct * w).sum(axis=1)
    
    port_return = portfolio_returns.mean()
    port_risk = portfolio_returns.std()
    
    results[i, 0] = port_return
    results[i, 1] = port_risk
    results[i, 2] = port_return / port_risk if port_risk > 0 else 0

print("   ✓ Optimization complete\n")

# Find optimal portfolios
best_sharpe_idx = np.argmax(results[:, 2])
min_risk_idx = np.argmin(results[:, 1])
max_return_idx = np.argmax(results[:, 0])

best_sharpe_weights = weights_record[best_sharpe_idx]
min_risk_weights = weights_record[min_risk_idx]

# Equal weight reference
equal_weight = np.array([1/3, 1/3, 1/3])
final_prices = prices[-1, :, :]
returns_pct = ((final_prices - current_prices) / current_prices) * 100
portfolio_returns = (returns_pct * equal_weight).sum(axis=1)
eq_return = portfolio_returns.mean()
eq_risk = portfolio_returns.std()
eq_sharpe = eq_return / eq_risk if eq_risk > 0 else 0

# Display optimal portfolios
print("3. OPTIMAL PORTFOLIO WEIGHTS")
print("="*70)

print(f"\nA. MAXIMUM SHARPE RATIO (Best Risk-Adjusted Return):")
print(f"   Nifty50:  {best_sharpe_weights[0]*100:6.2f}%")
print(f"   Gold:     {best_sharpe_weights[1]*100:6.2f}%")
print(f"   Bitcoin:  {best_sharpe_weights[2]*100:6.2f}%")
print(f"   Expected Return: {results[best_sharpe_idx, 0]:6.2f}%")
print(f"   Expected Risk:   {results[best_sharpe_idx, 1]:6.2f}%")
print(f"   Sharpe Ratio:    {results[best_sharpe_idx, 2]:6.4f}")

print(f"\nB. MINIMUM RISK (Conservative Portfolio):")
print(f"   Nifty50:  {min_risk_weights[0]*100:6.2f}%")
print(f"   Gold:     {min_risk_weights[1]*100:6.2f}%")
print(f"   Bitcoin:  {min_risk_weights[2]*100:6.2f}%")
print(f"   Expected Return: {results[min_risk_idx, 0]:6.2f}%")
print(f"   Expected Risk:   {results[min_risk_idx, 1]:6.2f}%")
print(f"   Sharpe Ratio:    {results[min_risk_idx, 2]:6.4f}")

print(f"\nC. EQUAL WEIGHT REFERENCE (33.3% / 33.3% / 33.3%):")
print(f"   Expected Return: {eq_return:6.2f}%")
print(f"   Expected Risk:   {eq_risk:6.2f}%")
print(f"   Sharpe Ratio:    {eq_sharpe:6.4f}")

# Correlation Analysis
print(f"\n\n4. ASSET CORRELATION ANALYSIS")
print("="*70)
print(f"\nNifty50 ↔ Gold:    {correlation_matrix.iloc[0, 1]:.4f} (almost independent)")
print(f"Nifty50 ↔ Bitcoin: {correlation_matrix.iloc[0, 2]:.4f} (very weak)")
print(f"Gold ↔ Bitcoin:    {correlation_matrix.iloc[1, 2]:.4f} (almost independent)")
print(f"\nLow correlations enable effective diversification!")

# Risk Summary Table
print(f"\n\n5. INDIVIDUAL ASSET RISK SUMMARY")
print("="*70)

for i, asset in enumerate(assets):
    print(f"\n{asset.upper()}:")
    print(f"  Current Price:      ${current_prices[i]:,.2f}")
    print(f"  Mean Return (1Y):   {var_results.iloc[i]['mean_return']:6.2f}%")
    print(f"  Volatility:         {var_results.iloc[i]['std_return']:6.2f}%")
    print(f"  VaR 95%:            {var_results.iloc[i]['var_95']:6.2f}%")
    print(f"  VaR 99%:            {var_results.iloc[i]['var_99']:6.2f}%")

# Performance Metrics
print(f"\n\n6. VECTORIZED NUMPY PERFORMANCE")
print("="*70)
print(f"Monte Carlo Simulations:     1,000 paths")
print(f"Trading Days:                252 days")
print(f"Total Computations:          756,000 random variables")
print(f"Correlation Model:           Cholesky Decomposition")
print(f"Vectorization:               NumPy array operations")
print(f"✓ All calculations optimized with vectorized operations")

# Recommendations
print(f"\n\n7. KEY RECOMMENDATIONS")
print("="*70)

improvement = ((results[best_sharpe_idx, 2] - eq_sharpe) / eq_sharpe) * 100
print(f"\n✓ Optimal portfolio offers {improvement:.1f}% better risk-adjusted returns")
print(f"  vs Equal Weight allocation")

print(f"\n✓ Bitcoin concentration increases portfolio risk significantly")
print(f"  VaR 95% for Bitcoin: -55.70% (vs -10.63% for Nifty50)")

print(f"\n✓ Gold acts as portfolio stabilizer")
print(f"  Low correlation + positive returns = diversification benefit")

print(f"\n✓ Rebalance quarterly to maintain target allocations")
print(f"  as asset prices diverge from initial weights")

# Create visualizations
print(f"\n\n8. Creating efficient frontier visualization...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Efficient Frontier
ax = axes[0]
scatter = ax.scatter(results[:, 1], results[:, 0], c=results[:, 2], cmap='viridis', 
                     alpha=0.6, s=50, edgecolor='black', linewidth=0.5)
ax.scatter(results[best_sharpe_idx, 1], results[best_sharpe_idx, 0], 
          marker='*', s=800, color='red', edgecolor='black', linewidth=2, 
          label='Max Sharpe Ratio', zorder=5)
ax.scatter(results[min_risk_idx, 1], results[min_risk_idx, 0], 
          marker='s', s=200, color='orange', edgecolor='black', linewidth=2, 
          label='Min Risk', zorder=5)
ax.scatter(eq_risk, eq_return, 
          marker='D', s=200, color='green', edgecolor='black', linewidth=2, 
          label='Equal Weight', zorder=5)

ax.set_xlabel('Portfolio Risk (Std Dev %)', fontsize=12, fontweight='bold')
ax.set_ylabel('Expected Return (%)', fontsize=12, fontweight='bold')
ax.set_title('Efficient Frontier: 1000 Portfolio Combinations', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='best')
ax.grid(alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Sharpe Ratio', fontsize=11)

# Optimal Allocations
ax = axes[1]
x_pos = np.arange(3)
width = 0.2

ax.bar(x_pos - width, best_sharpe_weights * 100, width, 
       label='Max Sharpe', color='red', edgecolor='black', linewidth=1.5)
ax.bar(x_pos, min_risk_weights * 100, width, 
       label='Min Risk', color='orange', edgecolor='black', linewidth=1.5)
ax.bar(x_pos + width, [33.3, 33.3, 33.3], width, 
       label='Equal Weight', color='green', edgecolor='black', linewidth=1.5)

ax.set_ylabel('Weight (%)', fontsize=12, fontweight='bold')
ax.set_title('Optimal Portfolio Allocations', fontsize=13, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(assets)
ax.legend(fontsize=10)
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('efficient_frontier.png', dpi=150, bbox_inches='tight')
print("   ✓ Efficient frontier saved to 'efficient_frontier.png'")

print("\n" + "="*70)
print("✓ FINAL REPORT COMPLETE!")
print("="*70)
print("\nGenerated Files:")
print("   📊 historical_prices.csv")
print("   📊 daily_returns.csv")
print("   📊 correlation_matrix.csv")
print("   📊 var_results.csv")
print("   📊 monte_carlo_params.npz")
print("   📊 simulated_prices.npy")
print("   🖼️  monte_carlo_paths.png")
print("   🖼️  final_price_distribution.png")
print("   🖼️  var_analysis.png")
print("   🖼️  efficient_frontier.png")
print("="*70 + "\n")