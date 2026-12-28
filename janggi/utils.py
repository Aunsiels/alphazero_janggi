import random
import subprocess
from enum import Enum
from time import sleep

from janggi.parameters import STOCKFISH_LOCATION

BOARD_HEIGHT = 10
BOARD_WIDTH = 9


class Color(Enum):
    BLUE = 1
    RED = -1


def get_random_board():
    from janggi.board import Board
    start_blue = random.choice(["won", "sang", "yang", "gwee"])
    start_red = random.choice(["won", "sang", "yang", "gwee"])
    board = Board(start_blue=start_blue, start_red=start_red)
    return board


def get_process_stockfish(board, time_control="st 30"):
    # Possible time controls:
    # st 30 -> 30 seconds per move
    # level 40 5 0 -> 40 moves in 5 minutes, 0=conventional clock time
    # level 40 0:30 0 -> 40 moves in 30 seconds
    # level 0 2 12 -> All game in 2 minutes, with an increment of 12 seconds
    process = subprocess.Popen([STOCKFISH_LOCATION],
                               stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,
                               universal_newlines=True)
    sleep(0.1)
    process.stdin.write("xboard\n")
    process.stdin.write("variant janggi\n")
    process.stdin.write("setboard " + board.to_fen(Color.BLUE, 0) + "\n")
    process.stdin.write(time_control + "\n")
    process.stdin.flush()
    return process
