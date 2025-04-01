import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
company_data = pd.read_csv(r"C:\Users\bolli\Desktop\ML\Project\datasets\sp500_companies.csv")
sp500_data = pd.read_csv(r"C:\Users\bolli\Desktop\ML\Project\datasets\sp500_index.csv")
stock_data = pd.read_csv(r"C:\Users\bolli\Desktop\ML\Project\datasets\1.csv")

# Convert 'Date' columns to datetime
sp500_data['Date'] = pd.to_datetime(sp500_data['Date'], errors='coerce')
# Explicitly specify the date format to avoid confusion
stock_data['Date'] = pd.to_datetime(stock_data['Date'], format='%d-%m-%Y', errors='coerce')


# Check if Symbol column exists in stock_data
if 'Symbol' not in stock_data.columns:
    stock_data['Symbol'] = "UNKNOWN"

# Merge stock data with S&P 500 based on date
merged_data = stock_data.merge(sp500_data, on='Date', how='left', suffixes=('', '_sp500'))

# Compute stock returns
merged_data['Stock_Return'] = merged_data['AdjClose'].pct_change()
merged_data['SP500_Return'] = merged_data['S&P500'].pct_change()

# Ensure Symbol column exists before merging
if 'Symbol' not in merged_data.columns:
    raise KeyError("'Symbol' column is missing in merged_data")
if 'Symbol' not in company_data.columns:
    raise KeyError("'Symbol' column is missing in company_data")

# Merge company financial data
final_data = merged_data.merge(company_data, on='Symbol', how='left')

# Compute excess return over S&P 500
final_data['Excess_Return'] = final_data['Stock_Return'] - final_data['SP500_Return']

# Visualization
plt.figure(figsize=(12, 6))
plt.plot(final_data['Date'], final_data['Stock_Return'], label='Stock Return', alpha=0.7)
plt.plot(final_data['Date'], final_data['SP500_Return'], label='S&P 500 Return', alpha=0.7)
plt.legend()
plt.title('Stock vs S&P 500 Returns')
plt.show()

# Save final dataset
final_data.to_csv('final_merged_data.csv', index=False)
