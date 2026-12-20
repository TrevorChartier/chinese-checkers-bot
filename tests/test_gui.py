"""Behavioral tests for the GUI game-session controller."""

import unittest

from chinese_checkers import GameState, IllegalMoveError, MinimaxAgent, Player
from chinese_checkers.gui import GameSession, _axial_to_unit


class GameSessionTests(unittest.TestCase):
    def test_selecting_and_playing_human_move_updates_the_state(self) -> None:
        session = GameSession()
        move = session.state.legal_moves()[0]

        available = session.select_piece(move.start)
        played = session.play_human_move(move.end)

        self.assertIn(move, available)
        self.assertEqual(played, move)
        self.assertEqual(session.state.current_player, Player.RED)
        self.assertIsNone(session.selected_start)
        self.assertIsNone(session.last_agent_move)

    def test_agent_turn_returns_control_to_the_human(self) -> None:
        session = GameSession(
            agent=MinimaxAgent(Player.RED, depth=1),
        )
        human_move = session.state.legal_moves()[0]
        session.select_piece(human_move.start)
        session.play_human_move(human_move.end)

        agent_move = session.play_agent_move()

        self.assertIn(agent_move.end, session.state.pieces[Player.RED])
        self.assertNotIn(agent_move.start, session.state.pieces[Player.RED])
        self.assertEqual(session.state.current_player, Player.BLUE)
        self.assertEqual(session.state.turn_number, 2)
        self.assertEqual(session.last_agent_move, agent_move)

    def test_reset_restores_the_opening_position(self) -> None:
        session = GameSession()
        move = session.state.legal_moves()[0]
        session.select_piece(move.start)
        session.play_human_move(move.end)

        session.reset()

        self.assertEqual(
            session.state,
            GameState.initial(first_player=Player.BLUE),
        )
        self.assertIsNone(session.selected_start)
        self.assertIsNone(session.last_agent_move)

    def test_human_and_agent_must_be_different_players(self) -> None:
        with self.assertRaises(ValueError):
            GameSession(agent=MinimaxAgent(Player.BLUE))

    def test_default_session_starts_green_agent_in_the_bottom_camp(self) -> None:
        session = GameSession()

        self.assertEqual(session.human_player, Player.BLUE)
        self.assertEqual(session.agent.player, Player.RED)
        self.assertEqual(
            session.state.pieces[Player.RED],
            session.state.board.home_camp(Player.RED),
        )

    def test_invalid_human_destination_is_rejected(self) -> None:
        session = GameSession()
        move = session.state.legal_moves()[0]
        session.select_piece(move.start)

        with self.assertRaises(IllegalMoveError):
            session.play_human_move(move.start)

    def test_board_projection_gives_camps_flat_rows(self) -> None:
        board = GameState.initial().board
        red_camp = board.home_camp(Player.RED)
        base_row = [position for position in red_camp if position[0] == 5]
        base_y = {_axial_to_unit(position)[1] for position in base_row}
        base_x = sum(_axial_to_unit(position)[0] for position in base_row) / len(base_row)
        tip_x, tip_y = _axial_to_unit((8, -4))

        self.assertEqual(len(base_row), 4)
        self.assertEqual(len(base_y), 1)
        self.assertAlmostEqual(tip_x, base_x)
        self.assertGreater(tip_y, next(iter(base_y)))

    def test_board_projection_gives_the_center_a_regular_hexagon(self) -> None:
        center_vertices = (
            (4, -4),
            (4, 0),
            (0, 4),
            (-4, 4),
            (-4, 0),
            (0, -4),
        )
        points = [_axial_to_unit(position) for position in center_vertices]
        side_lengths = [
            ((points[index][0] - points[(index + 1) % 6][0]) ** 2
             + (points[index][1] - points[(index + 1) % 6][1]) ** 2) ** 0.5
            for index in range(6)
        ]

        for side_length in side_lengths[1:]:
            self.assertAlmostEqual(side_length, side_lengths[0])


if __name__ == "__main__":
    unittest.main()
