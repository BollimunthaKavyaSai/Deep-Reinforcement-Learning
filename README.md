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

## Setup and Installation

1. Clone the repository:
