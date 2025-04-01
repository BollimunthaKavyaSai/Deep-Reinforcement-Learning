from sklearn.metrics import precision_score, recall_score, f1_score

# Function to calculate precision, recall, and F1-score for the model predictions
def calculate_metrics(y_true, y_pred):
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=1)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=1)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=1)
    return precision, recall, f1

# Modified Model training and evaluation function
def train_and_evaluate(model_name, model_class, env, total_timesteps=10000):
    # Create environment for model training
    eval_env = DummyVecEnv([lambda: env])
    model = model_class("MlpPolicy", eval_env, verbose=1)
    
    # Train model
    model.learn(total_timesteps=total_timesteps)

    # Evaluate the model
    y_true = []
    y_pred = []
    returns = []  # To store the returns for Sharpe and CVaR calculation
    
    obs = eval_env.reset()
    done = False
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, done, _ = eval_env.step(action)
        
        # Track the ground truth (correct action for the state) - you need to decide on this
        # For example, using price changes or any other heuristic
        # This is just an example; replace it with an actual method of determining the correct action
        correct_action = 0  # Define the correct action (Buy, Hold, Sell) based on some logic
        y_true.append(correct_action)
        y_pred.append(action)
        
        # Collect returns for Sharpe and CVaR calculation
        returns.append(rewards)
    
    # Calculate performance metrics
    precision, recall, f1 = calculate_metrics(y_true, y_pred)
    sharpe_ratio = calculate_sharpe_ratio(returns)
    cvar = calculate_cvar(returns)
    
    return y_true, y_pred, precision, recall, f1, sharpe_ratio, cvar

# Modify the rest of the script to handle these metrics

if __name__ == "__main__":
    data = load_data(r"preprocessed_final_data.csv")
    data = create_features(data)
    env = StockTradingEnv(data)
    print("Environment initialized successfully.")

    # Train and evaluate DQN
    print("Training DQN...")
    y_true_dqn, y_pred_dqn, precision_dqn, recall_dqn, f1_dqn, sharpe_dqn, cvar_dqn = train_and_evaluate("DQN", DQN, env)
    classification_metrics(y_true_dqn, y_pred_dqn)
    plot_confusion_matrix(y_true_dqn, y_pred_dqn)
    print(f"DQN Precision: {precision_dqn}, Recall: {recall_dqn}, F1-Score: {f1_dqn}")
    print(f"DQN Sharpe Ratio: {sharpe_dqn}")
    print(f"DQN CVaR: {cvar_dqn}")

    # Train and evaluate PPO
    print("Training PPO...")
    y_true_ppo, y_pred_ppo, precision_ppo, recall_ppo, f1_ppo, sharpe_ppo, cvar_ppo = train_and_evaluate("PPO", PPO, env)
    classification_metrics(y_true_ppo, y_pred_ppo)
    plot_confusion_matrix(y_true_ppo, y_pred_ppo)
    print(f"PPO Precision: {precision_ppo}, Recall: {recall_ppo}, F1-Score: {f1_ppo}")
    print(f"PPO Sharpe Ratio: {sharpe_ppo}")
    print(f"PPO CVaR: {cvar_ppo}")

    # Train and evaluate A2C
    print("Training A2C...")
    y_true_a2c, y_pred_a2c, precision_a2c, recall_a2c, f1_a2c, sharpe_a2c, cvar_a2c = train_and_evaluate("A2C", A2C, env)
    classification_metrics(y_true_a2c, y_pred_a2c)
    plot_confusion_matrix(y_true_a2c, y_pred_a2c)
    print(f"A2C Precision: {precision_a2c}, Recall: {recall_a2c}, F1-Score: {f1_a2c}")
    print(f"A2C Sharpe Ratio: {sharpe_a2c}")
    print(f"A2C CVaR: {cvar_a2c}")

    # Compare performance of all models
    print("Model comparison complete.")

    # Plot comparison for Precision, Recall, F1-Score
    precision_metrics = [precision_dqn, precision_ppo, precision_a2c]
    recall_metrics = [recall_dqn, recall_ppo, recall_a2c]
    f1_metrics = [f1_dqn, f1_ppo, f1_a2c]
    model_names = ['DQN', 'PPO', 'A2C']

    plot_comparison_metrics(precision_metrics, recall_metrics, f1_metrics, model_names)
