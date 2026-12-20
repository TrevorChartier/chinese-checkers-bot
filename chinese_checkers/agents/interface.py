"""Interfaces implemented by Chinese Checkers agents."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..engine import GameState, Move, Player


@runtime_checkable
class Agent(Protocol):
    """Interface required for an agent to participate in a game."""

    player: Player

    def choose_move(self, state: GameState) -> Move:
        """Choose a legal move for the agent's player."""

