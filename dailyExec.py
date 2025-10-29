from AlpacaTradingSB3 import AlpacaPaperTrading
import logging
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(filename='dailyexec.log', format='%(asctime)s %(message)s', level=logging.INFO)

API_KEY = os.getenv("API_KEY")
API_SECRET = os.getenv("API_SECRET")
API_BASE_URL = 'https://paper-api.alpaca.markets'
data_url = 'wss://data.alpaca.markets'

paper_trading = AlpacaPaperTrading(ticker_list = ['AAPL'], 
                                       time_interval = '1Min', 
                                       cwd = './dqn_trading/dqn_trained.pth', 
                                       scaler = './dqn_trading/scaler.pkl', 
                                       API_KEY = API_KEY, 
                                       API_SECRET = API_SECRET, 
                                       API_BASE_URL = API_BASE_URL)

paper_trading.run()
