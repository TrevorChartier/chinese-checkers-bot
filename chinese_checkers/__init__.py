"""Core rules and state management for two-player Chinese Checkers."""

from .agents import Agent, MinimaxAgent
from .engine import Board, Coordinate, GameState, IllegalMoveError, Move, Player

__all__ = [
    "Board",
    "Coordinate",
    "Agent",
    "GameState",
    "IllegalMoveError",
    "MinimaxAgent",
    "Move",
    "Player",
]
