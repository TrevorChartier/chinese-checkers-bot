"""Behavioral tests for the Chinese Checkers board engine."""

import unittest

from chinese_checkers import Board, GameState, IllegalMoveError, Move, Player


class BoardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.board = Board.standard()

    def test_standard_board_has_121_cells_and_two_opposite_camps(self) -> None:
        self.assertEqual(len(self.board.cells), 121)
        self.assertEqual(len(self.board.home_camp(Player.RED)), 10)
        self.assertEqual(len(self.board.home_camp(Player.BLUE)), 10)
        self.assertEqual(len(self.board.camps), 6)
        self.assertEqual(sum(len(camp) for camp in self.board.camps), 60)
        self.assertEqual(
            self.board.goal_camp(Player.RED),
            self.board.home_camp(Player.BLUE),
        )
        self.assertEqual(
            self.board.goal_camp(Player.BLUE),
            self.board.home_camp(Player.RED),
        )
        self.assertTrue(
            self.board.home_camp(Player.RED).isdisjoint(
                self.board.home_camp(Player.BLUE)
            )
        )

    def test_jump_generation_supports_multiple_hops(self) -> None:
        start = (0, 0)
        occupied = frozenset({start, (1, 0), (3, 0)})

        moves = self.board.moves_for_piece(start, occupied)

        self.assertIn(Move(start, (2, 0), ((2, 0),)), moves)
        self.assertIn(Move(start, (4, 0), ((2, 0), (4, 0))), moves)

    def test_jump_requires_occupied_midpoint_and_empty_landing(self) -> None:
        start = (0, 0)

        no_midpoint = self.board.moves_for_piece(start, frozenset({start}))
        blocked_landing = self.board.moves_for_piece(
            start, frozenset({start, (1, 0), (2, 0)})
        )

        self.assertNotIn((2, 0), {move.end for move in no_midpoint})
        self.assertNotIn((2, 0), {move.end for move in blocked_landing})


class GameStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = GameState.initial()

    def test_initial_state_places_ten_pieces_in_each_home_camp(self) -> None:
        self.assertEqual(
            self.state.pieces[Player.RED],
            self.state.board.home_camp(Player.RED),
        )
        self.assertEqual(
            self.state.pieces[Player.BLUE],
            self.state.board.home_camp(Player.BLUE),
        )
        self.assertEqual(len(self.state.occupied), 20)
        self.assertIsNone(self.state.winner)

    def test_applying_move_updates_piece_and_turn(self) -> None:
        move = next(
            move for move in self.state.legal_moves() if not move.is_jump
        )

        next_state = self.state.apply_move(move)

        self.assertNotIn(move.start, next_state.pieces[Player.RED])
        self.assertIn(move.end, next_state.pieces[Player.RED])
        self.assertEqual(next_state.current_player, Player.BLUE)
        self.assertEqual(next_state.turn_number, 1)
        self.assertEqual(len(next_state.occupied), 20)

    def test_pieces_in_goal_camp_cannot_leave_it(self) -> None:
        red_goal = self.state.board.goal_camp(Player.RED)
        red_positions = frozenset(
            {next(iter(red_goal))}
            | set(tuple(self.state.board.home_camp(Player.RED))[:9])
        )
        blue_positions = frozenset(
            sorted(self.state.board.cells - red_positions)[:10]
        )
        custom_state = GameState(
            board=self.state.board,
            pieces={
                Player.RED: red_positions,
                Player.BLUE: blue_positions,
            },
        )

        self.assertTrue(
            all(
                move.start not in red_goal or move.end in red_goal
                for move in custom_state.legal_moves(Player.RED)
            )
        )

    def test_filling_goal_camp_ends_game(self) -> None:
        red_goal = self.state.board.goal_camp(Player.RED)
        won_state = GameState(
            board=self.state.board,
            pieces={
                Player.RED: red_goal,
                Player.BLUE: self.state.board.home_camp(Player.RED),
            },
        )

        self.assertEqual(won_state.winner, Player.RED)
        self.assertTrue(won_state.is_game_over)
        self.assertEqual(won_state.legal_moves(), ())
        with self.assertRaises(IllegalMoveError):
            won_state.apply_move(Move((0, 0), (1, 0), ((1, 0),)))

    def test_rejects_a_move_that_is_not_generated_for_the_current_state(self) -> None:
        with self.assertRaises(IllegalMoveError):
            self.state.apply_move(Move((8, -4), (8, -3), ((8, -3),)))


if __name__ == "__main__":
    unittest.main()
