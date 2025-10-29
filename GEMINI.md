# Project Overview

This project uses Reinforcement Learning to train a trading agent for stock trading. It utilizes the Stable Baselines3 library to train a Deep Q-Network (DQN) agent in a custom trading environment built with OpenAI Gym. The project is designed to trade a single stock, with 'AAPL' as the default ticker.

The project is structured as follows:

- `trading_env.py`: Defines the custom OpenAI Gym environment for the trading simulation. It includes a `DataSource` class to load and preprocess historical stock data and a `TradingSimulator` class to simulate trading.
- `train_sb3.py`: The main script for training the DQN model. It configures the environment, model hyperparameters, and initiates the training process.
- `SB3 Training.ipynb`: A Jupyter Notebook for interactive training and experimentation. It mirrors the logic in `train_sb3.py`.
- `AlpacaTradingSB3.py`: Implements a class for paper trading on the Alpaca platform using a trained model.

# Key Technologies

- **Python**: The core programming language.
- **Stable Baselines3**: For the DQN reinforcement learning agent.
- **OpenAI Gym**: For creating and interacting with the trading environment.
- **Alpaca Trade API**: For paper trading execution.
- **Pandas & NumPy**: For data manipulation and numerical operations.
- **TA-Lib**: For calculating technical analysis indicators.
- **Jupyter Notebook**: For interactive development.

# Building and Running

## 1. Training the Model

To train the trading agent, run the `train_sb3.py` script:

```bash
python train_sb3.py
```

**Note:** The training script currently uses a hardcoded path to the data file: `'C:\Users\WeiZhao\GitHub\machine-learning-for-trading\data\assets.h5'`. You will need to update this path in `trading_env.py` to point to your data file.

The script will train a DQN model and save the training logs to the `./dqn_trading/` directory for Tensorboard visualization.

## 2. Paper Trading

After training a model and saving it, you can use `AlpacaTradingSB3.py` to run a paper trading bot. You will need to have an Alpaca account and API keys.

You would need to modify the script to load your trained model and provide your API keys, then instantiate and run the `AlpacaPaperTrading` class.

# Development Conventions

- The code is object-oriented, with clear separation of concerns into classes for data handling, simulation, and the trading environment.
- Logging is used to provide information about the training and trading processes.
- A custom Tensorboard callback is implemented in `train_sb3.py` to log additional metrics during training.
