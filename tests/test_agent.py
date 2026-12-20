"""Behavioral tests for the Minimax Chinese Checkers agent."""

import unittest

from chinese_checkers import (
    Agent,
    Board,
    GameState,
    IllegalMoveError,
    MinimaxAgent,
    Player,
)


def _state_with_immediate_red_win() -> tuple[GameState, tuple[int, int]]:
    board = Board.standard()
    red_goal = board.goal_camp(Player.RED)
    destination, start = next(
        (position, neighbor)
        for position in sorted(red_goal)
        for neighbor in board.neighbors(position)
        if neighbor not in red_goal
    )
    red_positions = (red_goal - {destination}) | {start}
    blue_positions = frozenset(
        sorted(board.cells - red_positions - red_goal)[:10]
    )
    return (
        GameState(
            board=board,
            pieces={Player.RED: red_positions, Player.BLUE: blue_positions},
            current_player=Player.RED,
        ),
        destination,
    )


class MinimaxAgentTests(unittest.TestCase):
    def test_minimax_implements_agent_interface(self) -> None:
        self.assertIsInstance(MinimaxAgent(Player.RED), Agent)

    def test_depth_must_be_positive_integer(self) -> None:
        with self.assertRaises(ValueError):
            MinimaxAgent(Player.RED, depth=0)

    def test_choose_move_requires_the_agent_to_be_on_turn(self) -> None:
        state = GameState.initial()

        with self.assertRaises(ValueError):
            MinimaxAgent(Player.BLUE).choose_move(state)

    def test_depth_one_agent_takes_an_immediate_winning_move(self) -> None:
        state, destination = _state_with_immediate_red_win()
        agent = MinimaxAgent(Player.RED, depth=1)

        move = agent.choose_move(state)
        next_state = state.apply_move(move)

        self.assertEqual(move.end, destination)
        self.assertEqual(next_state.winner, Player.RED)

    def test_agent_returns_a_legal_move_without_mutating_state(self) -> None:
        state = GameState.initial()
        agent = MinimaxAgent(Player.RED, depth=2)

        move = agent.choose_move(state)

        self.assertIn(move, state.legal_moves())
        self.assertEqual(state.current_player, Player.RED)
        self.assertEqual(state.turn_number, 0)

    def test_agent_rejects_a_position_with_no_legal_move(self) -> None:
        board = Board.standard()
        red_tip = (8, -4)
        blue_positions = set(board.neighbors(red_tip))
        for neighbor in tuple(blue_positions):
            direction = (
                neighbor[0] - red_tip[0],
                neighbor[1] - red_tip[1],
            )
            landing = (
                neighbor[0] + direction[0],
                neighbor[1] + direction[1],
            )
            if landing in board.cells:
                blue_positions.add(landing)
        state = GameState(
            board=board,
            pieces={
                Player.RED: frozenset({red_tip}),
                Player.BLUE: frozenset(blue_positions),
            },
            current_player=Player.RED,
        )

        with self.assertRaises(IllegalMoveError):
            MinimaxAgent(Player.RED).choose_move(state)


if __name__ == "__main__":
    unittest.main()
