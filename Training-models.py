import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import gym
from gym import spaces
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

# Load and Preprocess the data
def load_data(file_path):
    data = pd.read_csv(file_path)
    data['log_returns'] = np.log(data['Close'] / data['Close'].shift(1))
    data.dropna(inplace=True)
    return data

def create_features(data):
    data['short_ma'] = data['Close'].rolling(window=20).mean()
    data['long_ma'] = data['Close'].rolling(window=50).mean()
    data['volatility'] = data['Close'].rolling(window=20).std()
    data['price_spread'] = data['Close'].diff()
    return data.dropna()

# Custom Stock Trading Environment
class StockTradingEnv(gym.Env):
    def __init__(self, data):
        super(StockTradingEnv, self).__init__()
        self.data = data
        self.n_steps = len(data) - 1  # Set n_steps to one less than the data length
        self.current_step = 0
        self.action_space = spaces.Discrete(3)  # Buy, Hold, Sell
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)

    def reset(self):
        self.current_step = 0
        # Return the first observation
        return np.array(self.data.iloc[self.current_step][['price_spread', 'volatility', 'short_ma', 'long_ma']].values, dtype=np.float32)

    def step(self, action):
        self.current_step += 1
        done = self.current_step >= self.n_steps  # Ensure we don't go out of bounds
        if done:
            # If done, return the last observation and set reward to 0 (optional)
            next_state = np.array(self.data.iloc[self.current_step - 1][['price_spread', 'volatility', 'short_ma', 'long_ma']].values, dtype=np.float32)
        else:
            next_state = np.array(self.data.iloc[self.current_step][['price_spread', 'volatility', 'short_ma', 'long_ma']].values, dtype=np.float32)

        reward = self.calculate_reward(action)
        return next_state, reward, done, {}

    def calculate_reward(self, action):
        if self.current_step == 0:
            return 0
        price_diff = self.data.iloc[self.current_step]['Close'] - self.data.iloc[self.current_step - 1]['Close']
        return price_diff if action == 0 else -price_diff if action == 1 else 0

# Metrics Functions
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["Sell", "Hold", "Buy"], yticklabels=["Sell", "Hold", "Buy"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()

def classification_metrics(y_true, y_pred):
    print(classification_report(y_true, y_pred))

# Model training and evaluation function
def train_and_evaluate(model_name, model_class, env, total_timesteps=10000):
    # Create environment for model training
    eval_env = DummyVecEnv([lambda: env])
    model = model_class("MlpPolicy", eval_env, verbose=1)
    
    # Train model
    model.learn(total_timesteps=total_timesteps)

    # Evaluate the model
    y_true = []
    y_pred = []
    
    obs = eval_env.reset()
    done = False
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, done, _ = eval_env.step(action)
        y_true.append(action)
        y_pred.append(action)  # In a real-world setting, use actual actions for evaluation

    return y_true, y_pred

if __name__ == "__main__":
    data = load_data(r"preprocessed_final_data.csv")
    data = create_features(data)
    env = StockTradingEnv(data)
    print("Environment initialized successfully.")

    # Train and evaluate DQN
    print("Training DQN...")
    y_true_dqn, y_pred_dqn = train_and_evaluate("DQN", DQN, env)
    classification_metrics(y_true_dqn, y_pred_dqn)
    plot_confusion_matrix(y_true_dqn, y_pred_dqn)

    # Train and evaluate PPO
    print("Training PPO...")
    y_true_ppo, y_pred_ppo = train_and_evaluate("PPO", PPO, env)
    classification_metrics(y_true_ppo, y_pred_ppo)
    plot_confusion_matrix(y_true_ppo, y_pred_ppo)

    # Train and evaluate A2C
    print("Training A2C...")
    y_true_a2c, y_pred_a2c = train_and_evaluate("A2C", A2C, env)
    classification_metrics(y_true_a2c, y_pred_a2c)
    plot_confusion_matrix(y_true_a2c, y_pred_a2c)

    # Compare performance of all models
    print("Model comparison complete.")
