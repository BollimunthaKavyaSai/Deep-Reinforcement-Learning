# Deep-Reinforcement-Learning

# Stock Trading with Deep Reinforcement Learning

## Overview
This project leverages **Deep Reinforcement Learning (DRL)** to develop an adaptive stock trading strategy. The agent learns to make **buy**, **sell**, or **hold** decisions based on historical market data to maximize **Excess Return** and manage risk.

## Files

### 1. **Comparing_models_using_evaluation_metrics.py**
   - Compares the performance of different models (DRL, ML, or baseline strategies) based on evaluation metrics such as Sharpe Ratio, Maximum Drawdown, and Cumulative Return.

### 2. **Preprocess_data.py**
   - Prepares and preprocesses the raw data for training, including data cleaning, normalization, and feature engineering.

### 3. **Training-models.py**
   - Handles the training of DRL models, such as PPO or DQN, and saves the best-performing model.

### 4. **merge_two_datasets.py**
   - Merges the stock data with market indices (e.g., S&P 500) for creating a more comprehensive dataset for model training.

### 5. **final_merged_data.csv**
   - Final dataset containing stock price data and relevant features (e.g., market index, technical indicators) used for training.

### 6. **preprocessed_final_data.csv**
   - Preprocessed data ready for model training, containing normalized and cleaned data.

### 7. **sp500.csv**
   - Historical data for the S&P 500 index, used as a benchmark for comparing stock performance.

### 8. **sp500_index.csv**
   - A detailed dataset of S&P 500 index data for use in training and evaluation.

### 9. **test_data.xlsx**
   - Unseen test data for evaluating the performance of the trained model.

This project implements a **Deep Reinforcement Learning (DRL)** agent for stock trading. The agent learns to make optimal buy, hold, or sell decisions based on historical stock market data to maximize excess returns over time. The project includes data preprocessing, model training, and evaluation using performance metrics such as **Sharpe Ratio**, **Maximum Drawdown**, and **Cumulative Returns**.

## Project Structure

- **`preprocess_data.py`**: Preprocesses the raw stock market data, including calculation of stock returns and excess returns.
- **`merge_two_datasets.py`**: Merges two datasets, e.g., stock data and S&P 500 index data, into a final dataset for training the model.
- **`training-models.py`**: Trains a DRL model (PPO) for stock trading using the preprocessed data.
- **`Comparing_models_using_evaluation_metrics.py`**: Compares different models using evaluation metrics like Sharpe Ratio, Maximum Drawdown, etc.
- **`final_merged_data.csv`**: The final merged dataset after preprocessing and merging of stock data.
- **`preprocessed_final_data.csv`**: The dataset used for model training after preprocessing.
- **`sp500.csv`**: Historical data for the S&P 500 index used in feature engineering.
- **`sp500_index.csv`**: Additional S&P 500 data.
- **`test_data.xlsx`**: Sample test data for evaluation.

## Dataset

The data used in this project includes historical stock market data (e.g., stock prices, volume, and S&P 500 index data). The data includes the following columns:

- **Open**: The opening price of the stock for the day.
- **High**: The highest price of the stock for the day.
- **Low**: The lowest price of the stock for the day.
- **Close**: The closing price of the stock for the day.
- **AdjClose**: The adjusted closing price of the stock (taking into account dividends and stock splits).
- **Volume**: The number of shares traded.
- **Rf**: The risk-free rate (used for calculating excess returns).
- **Ret_m_Rf_dvdy**: The return on the stock after adjusting for the risk-free rate and dividends.
- **S&P500**: The value of the S&P 500 index for the day.
- **Stock_Return**: The daily percentage return of the stock.
- **SP500_Return**: The daily percentage return of the S&P 500 index.
- **Excess_Return**: The difference between stock return and risk-free rate (used as the reward signal for the DRL model).
- **Year**: The year of the data.
- **Month**: The month of the data.
- **Day**: The day of the data.
- **Weekday**: The day of the week (0 for Monday, 6 for Sunday).

## Installation and Setup

### Requirements

- Python 3.x
- Required libraries:
    ```bash
    pip install pandas numpy matplotlib stable-baselines3 gym scikit-learn
    ```
