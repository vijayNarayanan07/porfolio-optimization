import numpy as np

# Load the .npy file
data = np.load('simulated_prices.npy')

# Display basic info
print("="*70)
print("SIMULATED PRICES DATA")
print("="*70)
print(f"\nShape: {data.shape}")
print(f"  - Rows (Trading Days): {data.shape[0]}")
print(f"  - Columns (Simulations): {data.shape[1]}")
print(f"  - Depth (Assets): {data.shape[2]}")

print(f"\nData Type: {data.dtype}")
print(f"Size in Memory: {data.nbytes / 1024 / 1024:.2f} MB")

# Display first few values
print(f"\n" + "="*70)
print("FIRST PRICES (Day 0, First 5 Simulations, All Assets)")
print("="*70)
print(f"\nDay 0 (Initial Prices):")
print(f"  Simulation 1: Nifty50=${data[0, 0, 0]:,.2f}, Gold=${data[0, 0, 1]:,.2f}, Bitcoin=${data[0, 0, 2]:,.2f}")
print(f"  Simulation 2: Nifty50=${data[0, 1, 0]:,.2f}, Gold=${data[0, 1, 1]:,.2f}, Bitcoin=${data[0, 1, 2]:,.2f}")
print(f"  Simulation 3: Nifty50=${data[0, 2, 0]:,.2f}, Gold=${data[0, 2, 1]:,.2f}, Bitcoin=${data[0, 2, 2]:,.2f}")

# Display last day prices (1-year forecast)
print(f"\n" + "="*70)
print("FINAL PRICES (Day 252, First 5 Simulations, All Assets)")
print("="*70)
print(f"\nDay 252 (1-Year Ahead):")
print(f"  Simulation 1: Nifty50=${data[-1, 0, 0]:,.2f}, Gold=${data[-1, 0, 1]:,.2f}, Bitcoin=${data[-1, 0, 2]:,.2f}")
print(f"  Simulation 2: Nifty50=${data[-1, 1, 0]:,.2f}, Gold=${data[-1, 1, 1]:,.2f}, Bitcoin=${data[-1, 1, 2]:,.2f}")
print(f"  Simulation 3: Nifty50=${data[-1, 2, 0]:,.2f}, Gold=${data[-1, 2, 1]:,.2f}, Bitcoin=${data[-1, 2, 2]:,.2f}")

# Get statistics
print(f"\n" + "="*70)
print("STATISTICS FROM SIMULATED PRICES")
print("="*70)

assets = ['Nifty50', 'Gold', 'Bitcoin']

for asset_idx, asset_name in enumerate(assets):
    # Extract final prices for this asset across all simulations
    final_prices = data[-1, :, asset_idx]
    
    print(f"\n{asset_name.upper()}:")
    print(f"  Mean:   ${final_prices.mean():,.2f}")
    print(f"  Median: ${np.median(final_prices):,.2f}")
    print(f"  Std:    ${final_prices.std():,.2f}")
    print(f"  Min:    ${final_prices.min():,.2f}")
    print(f"  Max:    ${final_prices.max():,.2f}")
    print(f"  5th %ile:  ${np.percentile(final_prices, 5):,.2f}")
    print(f"  95th %ile: ${np.percentile(final_prices, 95):,.2f}")

print("\n" + "="*70)