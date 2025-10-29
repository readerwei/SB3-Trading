# SB3 Trading

This project uses Reinforcement Learning to train a trading agent for stock trading. It utilizes the Stable Baselines3 library to train a Deep Q-Network (DQN) agent in a custom trading environment built with OpenAI Gym.

## Project Structure

- `trading_env.py`: Defines the custom OpenAI Gym environment for the trading simulation.
- `train_sb3.py`: The main script for training the DQN model.
- `SB3 Training.ipynb`: A Jupyter Notebook for interactive training and experimentation.
- `AlpacaTradingSB3.py`: Implements a class for paper trading on the Alpaca platform.
- `dailyExec.py`: An example script to run the paper trading bot.

## Getting Started

### Prerequisites

- Python 3.x
- Pip

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/SB3-Trading.git
    cd SB3-Trading
    ```

2.  Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```

### Data

The training data is loaded from a HDF5 file. You will need to download the data and place it in the correct directory. The current path is hardcoded in `trading_env.py` to `C:\Users\WeiZhao\GitHub\machine-learning-for-trading\data\assets.h5`. Please update this path to your local data file.

## Usage

### Training

To train the model, run the `train_sb3.py` script:

```bash
python train_sb3.py
```

This will train a DQN model and save the training logs to the `./dqn_trading/` directory.

### Paper Trading

1.  Create a `.env` file in the root of the project and add your Alpaca API keys:
    ```
    API_KEY=YOUR_API_KEY
    API_SECRET=YOUR_API_SECRET
    ```

2.  Run the `dailyExec.py` script to start the paper trading bot:
    ```bash
    python dailyExec.py
    ```

## Disclaimer

This project is for educational purposes only and should not be used for live trading with real money. Financial markets are volatile and trading involves substantial risks. The author and contributors are not responsible for any financial losses.
