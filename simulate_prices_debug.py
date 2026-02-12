import sys
print("Python version:", sys.version)
sys.stdout.flush()

import pandas as pd
import numpy as np
print("✓ Libraries imported")
sys.stdout.flush()

try:
    print("\n1. Loading Monte Carlo parameters...")
    data = np.load('monte_carlo_params.npz', allow_pickle=True)
    current_prices = data['current_prices']
    mu = data['mu']
    sigma = data['sigma']
    L = data['L']
    assets = data['assets'].tolist()
    print(f"   ✓ Loaded parameters for {len(assets)} assets")
    sys.stdout.flush()

    # Monte Carlo Configuration
    n_simulations = 1000
    n_days = 252
    dt = 1/252

    print(f"\n2. Monte Carlo Configuration:")
    print(f"   Simulations: {n_simulations:,}")
    print(f"   Trading days: {n_days}")
    sys.stdout.flush()

    # Initialize price matrix
    print(f"\n3. Initializing price matrix...")
    prices = np.zeros((n_days + 1, n_simulations, len(assets)))
    prices[0, :, :] = current_prices
    print(f"   ✓ Price matrix shape: {prices.shape}")
    sys.stdout.flush()

    print(f"\n4. Running Monte Carlo Simulation...")
    np.random.seed(42)
    
    # Generate random shocks
    print(f"   Generating random shocks...")
    Z = np.random.standard_normal((n_days, n_simulations, len(assets)))
    print(f"   ✓ Random shocks shape: {Z.shape}")
    sys.stdout.flush()

    # Apply Cholesky decomposition
    print(f"   Applying Cholesky correlation...")
    Z_correlated = np.zeros_like(Z)
    for t in range(n_days):
        for sim in range(n_simulations):
            Z_correlated[t, sim, :] = L @ Z[t, sim, :]
    print(f"   ✓ Correlated shocks applied")
    sys.stdout.flush()

    # Simulate prices using GBM
    print(f"   Simulating price paths...")
    for t in range(1, n_days + 1):
        drift_term = mu * dt
        diffusion_term = sigma * np.sqrt(dt) * Z_correlated[t-1, :, :]
        prices[t, :, :] = prices[t-1, :, :] * np.exp(drift_term + diffusion_term)
        
        if t % 50 == 0:
            print(f"      Progress: Day {t}/{n_days}")
            sys.stdout.flush()

    print(f"   ✓ Simulation complete!")
    sys.stdout.flush()

    print(f"\n5. Simulation Results Summary:")
    for asset_idx, asset_name in enumerate(assets):
        final_prices = prices[-1, :, asset_idx]
        print(f"\n   {asset_name}:")
        print(f"      Current:   ${current_prices[asset_idx]:,.2f}")
        print(f"      Mean (1Y): ${final_prices.mean():,.2f}")
        print(f"      Median:    ${np.percentile(final_prices, 50):,.2f}")
        print(f"      5th %ile:  ${np.percentile(final_prices, 5):,.2f}")
        print(f"      95th %ile: ${np.percentile(final_prices, 95):,.2f}")
        sys.stdout.flush()

    # Save results
    np.save('simulated_prices.npy', prices)
    print(f"\n   ✓ Simulated prices saved")
    sys.stdout.flush()

    print("\n✓ STEP 4 COMPLETE!")

except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.stdout.flush()