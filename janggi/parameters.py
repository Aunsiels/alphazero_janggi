import os

# Path of a large-board Fairy-Stockfish binary, only needed by StockfishPlayer
STOCKFISH_LOCATION = os.environ.get("JANGGI_STOCKFISH", "fairy-stockfish-largeboard_x86-64")

# A move creating a position for the MAX_REPETITIONS-th time is illegal, unless both sides have fewer
# than LOW_POINTS points (without Red's 1.5 bonus)
MAX_REPETITIONS = 3
LOW_POINTS = 30
