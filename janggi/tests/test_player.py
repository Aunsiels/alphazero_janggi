import shutil
import unittest

from janggi.board import Board
from janggi.game import Game
from janggi.parameters import STOCKFISH_LOCATION
from janggi.player import RandomPlayer
from janggi.stockfish_player import StockfishPlayer
from janggi.utils import Color, get_random_board, get_process_stockfish


class TestPlayer(unittest.TestCase):

    def test_random(self):
        player_blue = RandomPlayer(Color.BLUE)
        player_red = RandomPlayer(Color.RED)
        board = Board()
        game = Game(player_blue, player_red, board)
        game.run_game(200)
        print(repr(board))
        print(board)
        print(game.get_winner())

    @unittest.skipUnless(shutil.which(STOCKFISH_LOCATION), "set JANGGI_STOCKFISH to run this test")
    def test_stockfish(self):
        board = get_random_board()
        process = get_process_stockfish(board, "level 40 5 0")
        player_blue = StockfishPlayer(Color.BLUE, process, think_time=-1)
        player_red = StockfishPlayer(Color.RED, process, think_time=-1)
        game = Game(player_blue, player_red, board)
        winner = game.run_game(200)
        print(winner)
        print(repr(game.board))


if __name__ == '__main__':
    unittest.main()
