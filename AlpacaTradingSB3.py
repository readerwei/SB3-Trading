import alpaca_trade_api as tradeapi
import time
# import datetime
import threading
import logging

import pandas as pd
import numpy as np
# from sklearn.preprocessing import scale
import talib
import exchange_calendars

from stable_baselines3 import DQN

logger = logging.getLogger(__name__)
          
class AlpacaPaperTrading():

    def __init__(self,ticker_list, time_interval, cwd, scaler, API_KEY, API_SECRET, API_BASE_URL):
        #load agent        
        try:
            #load agent
            self.model = DQN.load(cwd)
            self.scaler = pd.read_pickle(scaler)
            print("Successfully load model", cwd)
        except:
            raise ValueError('Fail to load agent!')
            
        #connect to Alpaca trading API
        try:
            self.alpaca = tradeapi.REST(API_KEY,API_SECRET,API_BASE_URL, 'v2')
        except:
            raise ValueError('Fail to connect Alpaca. Please check account info and internet connection.')
        
        #read trading time interval
        if time_interval == '1s':
            self.time_interval = 1
        elif time_interval == '5s':
            self.time_interval = 5
        elif time_interval == '1Min':
            self.time_interval = 60
        elif time_interval == '5Min':
            self.time_interval = 60 * 5
        elif time_interval == '15Min':
            self.time_interval = 60 * 15
        else:
            raise ValueError('Time interval input is NOT supported yet.')
               
        #initialize account
        self.stocks = np.asarray([0] * len(ticker_list)) #stocks holding
        self.stocks_cd = np.zeros_like(self.stocks) 
        self.cash = None #cash record 
        self.stocks_df = pd.DataFrame(self.stocks, columns=['stocks'], index = ticker_list)
        self.asset_list = []
        self.price = np.asarray([0] * len(ticker_list))
        self.stockUniverse = ticker_list
        self.turbulence_bool = 0
        self.equities = []
        self.cal = exchange_calendars.get_calendar('NYSE')


    def fetch_data(self, ticker_list, time_interval, startday=None, limit=100, normalize=False):
        """calculate returns and percentiles, then removes missing values"""               
        data_df = pd.DataFrame()
        for tic in ticker_list:
            barset = self.alpaca.get_bars([tic], time_interval, start=startday, limit=limit).df  # [tic]
            barset["tic"] = tic
            barset = barset.reset_index()
            data_df = pd.concat([data_df, barset])

        df = data_df.loc[:, ['timestamp', 'tic', 'close', 'volume', 'low', 'high']].set_index(['timestamp', 'tic'])
        idx = pd.IndexSlice
        data_df = df.loc[idx[:, ticker_list], ['close', 'volume', 'low', 'high']].dropna().sort_index()

        self.price[0] = data_df.close.iloc[-1]

        data_df['returns'] = data_df.close.pct_change()
        data_df['ret_2'] = data_df.close.pct_change(2)
        data_df['ret_5'] = data_df.close.pct_change(5)
        data_df['ret_10'] = data_df.close.pct_change(10)
        data_df['ret_21'] = data_df.close.pct_change(21)
        data_df['rsi']  = talib.STOCHRSI(data_df.close)[1]
        data_df['macd'] = talib.MACD(data_df.close)[1]
        data_df['atr']  = talib.ATR(data_df.high, data_df.low, data_df.close)

        slowk, slowd = talib.STOCH(data_df.high, data_df.low, data_df.close)
        data_df['stoch'] = slowd - slowk
        data_df['atr']   = talib.ATR(data_df.high, data_df.low, data_df.close)
        data_df['ultosc'] = talib.ULTOSC(data_df.high, data_df.low, data_df.close)
        data_df = (data_df.replace((np.inf, -np.inf), np.nan)
                     .drop(['high', 'low', 'close', 'volume'], axis=1)
                     .dropna())

        r = data_df.returns.copy()
        if normalize:
            data_df = pd.DataFrame(self.scaler.transform(data_df.values),
                                     columns=data_df.columns,
                                     index=data_df.index)
            logger.debug(data_df[-10:])
        features = data_df.columns.drop('returns')
        data_df['returns'] = r  # don't scale returns
        data_df = data_df.loc[:, ['returns'] + list(features)]
        state = data_df.iloc[-1, :]
        return state


    def trade(self):
        positions = self.alpaca.list_positions()
        stocks = [0] * len(self.stockUniverse)
        for position in positions:
            if position.symbol in self.stockUniverse:
                ind = self.stockUniverse.index(position.symbol)
                stocks[ind] = ( abs(int(float(position.qty))))        
        self.stocks = np.asarray(stocks, dtype = float)
        cash = float(self.alpaca.get_account().cash)
        self.cash = cash

        sday = (pd.to_datetime('today') - pd.Timedelta(days=90))
        while not self.cal.is_session(sday.strftime("%Y-%m-%d")):
            sday -= pd.Timedelta(days=1)

        sday = sday.strftime("%Y-%m-%d")
        state = self.fetch_data(self.stockUniverse, '1Day', startday=sday, limit=100, normalize=True)
        action = self.model.predict(state)[0]

        index = 0
        logger.info(f"Today's action for {self.stockUniverse[index]}: {action}")

        if action == 0:
            sell_num_shares = self.stocks[index]
            qty =  abs(int(sell_num_shares))
            respSO = []
            tSubmitOrder = threading.Thread(target=self.submitOrder(qty, self.stockUniverse[index], 'sell', respSO))
            tSubmitOrder.start()
            tSubmitOrder.join()
            self.cash = float(self.alpaca.get_account().cash)
            self.stocks_cd[index] = 0

        elif action == 2:
            if self.cash < 0:
                tmp_cash = 0
            else:
                tmp_cash = self.cash / 3
            buy_num_shares = min(tmp_cash // self.price[index], 100)
            if (buy_num_shares != buy_num_shares): # if buy_num_change = nan
                qty = 0 # set to 0 quantity
            else:
                qty = abs(int(buy_num_shares))
            qty = abs(int(buy_num_shares))
            respSO = []
            tSubmitOrder = threading.Thread(target=self.submitOrder(qty, self.stockUniverse[index], 'buy', respSO))
            tSubmitOrder.start()
            tSubmitOrder.join()
            self.cash = float(self.alpaca.get_account().cash)
            self.stocks_cd[index] = 0
                
    def submitOrder(self, qty, stock, side, resp):
        if(qty > 0):
          try:
            self.alpaca.submit_order(stock, qty, side, "market", "day")
            logger.info("Market order of | " + str(qty) + " " + stock + " " + side + " | completed.")
            resp.append(True)
          except:
            logger.info("Order of | " + str(qty) + " " + stock + " " + side + " | did not go through.")
            resp.append(False)
        else:
          logger.info("Quantity is 0, order of | " + str(qty) + " " + stock + " " + side + " | not completed.")
          resp.append(True)


    def run(self):
        orders = self.alpaca.list_orders(status="open")
        for order in orders:
            if order.symbol in self.stockUniverse:
                self.alpaca.cancel_order(order.id)
    
        self.trade()
        last_equity = float(self.alpaca.get_account().last_equity)
        cur_time = time.time()
        self.equities.append([cur_time,last_equity])