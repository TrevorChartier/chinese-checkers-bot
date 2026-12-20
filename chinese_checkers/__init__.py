"""Core rules and state management for two-player Chinese Checkers."""

from .agent import MinimaxAgent
from .engine import Board, Coordinate, GameState, IllegalMoveError, Move, Player

__all__ = [
    "Board",
    "Coordinate",
    "GameState",
    "IllegalMoveError",
    "MinimaxAgent",
    "Move",
    "Player",
]
