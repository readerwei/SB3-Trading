# from time import time
# from collections import deque
# from random import sample

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import gym
from gym.envs.registration import register


class TensorboardCallback(BaseCallback):
    """
    Custom callback for plotting additional values in tensorboard.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._log_freq = 252

    def _on_step(self) -> bool:
        # Log scalar value (here a random variable)
#         print(self.training_env.envs)
        result = self.training_env.envs[-1].simulator.result()
        result = result.loc[~((result.nav==1) & (result.market_nav==1)), ]
        
        if result.shape[0] > 0:
            self.logger.record("numrows", result.shape[0])
            final = result.iloc[-1]
            market_nav = final.market_nav
            nav = final.nav * (1 + final.strategy_return)
            diff = nav - market_nav

            self.logger.record("navs", nav)
            self.logger.record("market_nav", market_nav)
            self.logger.record("diff", diff)
        return True



trading_days = 252
register(
    id='trading-v0',
    entry_point='trading_env:TradingEnvironment',
    max_episode_steps=trading_days
)

env = gym.make('trading-v0')

trading_cost_bps = 1e-3
time_cost_bps = 1e-4
env.env.trading_days = trading_days
env.env.trading_cost_bps = trading_cost_bps
env.env.time_cost_bps = time_cost_bps
env.env.ticker = 'AAPL'
env.seed(42)


policy_kwargs = dict(net_arch=[256, 256])

gamma = .99  # discount factor
tau = 100  # target network update frequency
learning_rate = 0.0001  # learning rate
l2_reg = 1e-6  # L2 regularization
replay_capacity = int(1e6)
batch_size = int(1024)
epsilon_start = 1.0
epsilon_end = .01
epsilon_decay_steps = 250
epsilon_exponential_decay = .99


model = DQN("MlpPolicy", env, verbose=1, policy_kwargs=policy_kwargs, learning_starts=1000, 
            learning_rate=learning_rate, buffer_size=replay_capacity, batch_size=batch_size, gamma=gamma, 
            target_update_interval=tau,
            exploration_initial_eps=epsilon_start, exploration_final_eps=epsilon_end, exploration_fraction=0.5,
            tensorboard_log="./dqn_trading/"
           )


model.learn(total_timesteps=252000, tb_log_name=f"test run", callback=TensorboardCallback())