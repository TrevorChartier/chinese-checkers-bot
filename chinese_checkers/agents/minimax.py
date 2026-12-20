"""Minimax-based Chinese Checkers agent."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf

from ..engine import (
    Coordinate,
    GameState,
    IllegalMoveError,
    Move,
    Player,
)
from .interface import Agent


_WIN_SCORE = 1_000_000
_GOAL_PIECE_SCORE = 100
_DISTANCE_SCORE = 10


@dataclass(frozen=True)
class MinimaxAgent(Agent):
    """Choose moves with depth-limited Minimax and alpha-beta pruning.

    Args:
        player: The player controlled by this agent.
        depth: Number of half-turns to search. A depth of one evaluates each
            immediately available move without looking at the opponent's reply.
    """

    player: Player
    depth: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError("Search depth must be a positive integer.")

    def choose_move(self, state: GameState) -> Move:
        """Choose the highest-scoring legal move for the agent's player.

        Raises:
            ValueError: If it is not the agent's turn.
            IllegalMoveError: If the game is over or no legal move exists.
        """

        if state.current_player is not self.player:
            raise ValueError("The agent can only choose a move on its turn.")
        if state.is_game_over:
            raise IllegalMoveError("The game is already over.")

        legal_moves = state.legal_moves()
        if not legal_moves:
            raise IllegalMoveError("No legal moves are available.")

        best_move = legal_moves[0]
        best_score = -inf
        alpha = -inf
        beta = inf

        for move in self._ordered_moves(state, legal_moves):
            child = state.apply_move(move)
            score = self._search(child, self.depth - 1, alpha, beta)
            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, best_score)

        return best_move

    def evaluate(self, state: GameState) -> int:
        """Score a position from this agent's perspective.

        Winning positions receive a dominant score. Non-terminal positions
        reward pieces in the goal camp, shorter distance to that camp, and
        greater mobility relative to the opponent.
        """

        winner = state.winner
        if winner is self.player:
            return _WIN_SCORE - state.turn_number
        if winner is not None:
            return -_WIN_SCORE + state.turn_number

        opponent = _other_player(self.player)
        own_goal = state.board.goal_camp(self.player)
        opponent_goal = state.board.goal_camp(opponent)
        own_pieces = state.pieces[self.player]
        opponent_pieces = state.pieces[opponent]

        own_distance = sum(
            _distance_to_camp(position, own_goal) for position in own_pieces
        )
        opponent_distance = sum(
            _distance_to_camp(position, opponent_goal)
            for position in opponent_pieces
        )
        own_goal_pieces = len(own_pieces & own_goal)
        opponent_goal_pieces = len(opponent_pieces & opponent_goal)
        own_mobility = len(state.legal_moves(self.player))
        opponent_mobility = len(state.legal_moves(opponent))

        return (
            (own_goal_pieces - opponent_goal_pieces) * _GOAL_PIECE_SCORE
            + (opponent_distance - own_distance) * _DISTANCE_SCORE
            + own_mobility
            - opponent_mobility
        )

    def _search(
        self,
        state: GameState,
        depth_remaining: int,
        alpha: float,
        beta: float,
    ) -> int | float:
        if depth_remaining == 0 or state.is_game_over:
            return self.evaluate(state)

        legal_moves = state.legal_moves()
        if not legal_moves:
            return self.evaluate(state)

        maximizing = state.current_player is self.player
        if maximizing:
            value: int | float = -inf
            for move in self._ordered_moves(state, legal_moves):
                value = max(
                    value,
                    self._search(
                        state.apply_move(move),
                        depth_remaining - 1,
                        alpha,
                        beta,
                    ),
                )
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
            return value

        value = inf
        for move in self._ordered_moves(state, legal_moves):
            value = min(
                value,
                self._search(
                    state.apply_move(move),
                    depth_remaining - 1,
                    alpha,
                    beta,
                ),
            )
            beta = min(beta, value)
            if beta <= alpha:
                break
        return value

    def _ordered_moves(
        self,
        state: GameState,
        moves: tuple[Move, ...],
    ) -> tuple[Move, ...]:
        mover = state.current_player
        goal = state.board.goal_camp(mover)

        def priority(move: Move) -> tuple[int, int, int]:
            before = _distance_to_camp(move.start, goal)
            after = _distance_to_camp(move.end, goal)
            return (
                before - after,
                int(move.end in goal),
                len(move.path),
            )

        return tuple(sorted(moves, key=priority, reverse=True))


def _distance_to_camp(
    position: Coordinate,
    camp: frozenset[Coordinate],
) -> int:
    return min(_hex_distance(position, target) for target in camp)


def _hex_distance(first: Coordinate, second: Coordinate) -> int:
    delta_q = first[0] - second[0]
    delta_r = first[1] - second[1]
    return max(abs(delta_q), abs(delta_r), abs(delta_q + delta_r))


def _other_player(player: Player) -> Player:
    return Player.BLUE if player is Player.RED else Player.RED
