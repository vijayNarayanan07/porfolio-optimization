import sys
print("Python version:", sys.version)

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta

# Define assets and their tickers
assets = {
    'Nifty50': '^NSEI',
    'Gold': 'GC=F',
    'Bitcoin': 'BTC-USD'
}

print("\nStarting data download...")

# Download 5 years of historical data
end_date = datetime.now()
start_date = end_date - timedelta(days=5*365)

print(f"Date range: {start_date.date()} to {end_date.date()}")

data = {}
for asset_name, ticker in assets.items():
    print(f"\nDownloading {asset_name} ({ticker})...")
    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        print(f"Columns available: {df.columns.tolist()}")
        
        # Handle both single and multi-asset downloads
        if isinstance(df.columns, pd.MultiIndex):
            close_price = df['Close'].squeeze()
        elif 'Adj Close' in df.columns:
            close_price = df['Adj Close']
        elif 'Close' in df.columns:
            close_price = df['Close']
        else:
            close_price = df.iloc[:, 0]  # Take first column if unsure
        
        data[asset_name] = close_price
        print(f"✓ Downloaded {asset_name} - {len(close_price)} records")
    except Exception as e:
        print(f"✗ Error downloading {asset_name}: {e}")
        import traceback
        traceback.print_exc()

# Combine into a single DataFrame
price_data = pd.DataFrame(data)
print("\n" + "="*50)
print("Data shape:", price_data.shape)
print("="*50)
print("\nFirst few rows:")
print(price_data.head())
print("\nLast few rows:")
print(price_data.tail())
print("\nData types:")
print(price_data.dtypes)
print("\nMissing values:")
print(price_data.isnull().sum())

# Save for next steps
price_data.to_csv('historical_prices.csv')
print("\n✓ Data saved to 'historical_prices.csv'")