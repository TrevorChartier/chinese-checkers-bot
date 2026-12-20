"""Board geometry, move generation, and state transitions for Chinese Checkers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping


Coordinate = tuple[int, int]


class Player(Enum):
    """The two players in the standard board configuration."""

    RED = "red"
    BLUE = "blue"


PLAYERS = (Player.RED, Player.BLUE)


class IllegalMoveError(ValueError):
    """Raised when a move is not legal in the current game state."""


@dataclass(frozen=True)
class Move:
    """Describe one move and, for jumps, the landing positions along its path.

    Args:
        start: The piece's initial coordinate.
        end: The piece's final coordinate.
        path: Landing coordinates after each step or jump. A single-step move
            has one coordinate in its path; a multi-hop move has one coordinate
            per hop.
    """

    start: Coordinate
    end: Coordinate
    path: tuple[Coordinate, ...]

    @property
    def is_jump(self) -> bool:
        """Return whether the move uses one or more jumps."""

        return len(self.path) > 1 or (
            len(self.path) == 1 and _distance(self.start, self.end) == 2
        )


@dataclass(frozen=True)
class Board:
    """The playable cells and home camps of a two-player board."""

    cells: frozenset[Coordinate]
    home_camps: Mapping[Player, frozenset[Coordinate]]
    camps: tuple[frozenset[Coordinate], ...] = ()

    def __post_init__(self) -> None:
        normalized_cells = frozenset(self.cells)
        normalized_camps = {
            player: frozenset(camp)
            for player, camp in self.home_camps.items()
        }
        normalized_all_camps = tuple(
            frozenset(camp) for camp in self.camps
        )

        if not normalized_cells:
            raise ValueError("A board must contain at least one playable cell.")
        if set(normalized_camps) != set(PLAYERS):
            raise ValueError("A two-player board needs exactly RED and BLUE camps.")
        if any(not camp <= normalized_cells for camp in normalized_camps.values()):
            raise ValueError("Every camp position must be a playable cell.")
        if normalized_camps[Player.RED] & normalized_camps[Player.BLUE]:
            raise ValueError("Player camps must not overlap.")
        if normalized_all_camps:
            if len(normalized_all_camps) != 6:
                raise ValueError("A standard board needs six camps.")
            if any(len(camp) != 10 for camp in normalized_all_camps):
                raise ValueError("Every standard camp needs ten positions.")
            if len(set().union(*normalized_all_camps)) != 60:
                raise ValueError("Standard camps must not overlap.")
            if any(not camp <= normalized_cells for camp in normalized_all_camps):
                raise ValueError("Every camp position must be a playable cell.")

        object.__setattr__(self, "cells", normalized_cells)
        object.__setattr__(self, "home_camps", MappingProxyType(normalized_camps))
        object.__setattr__(self, "camps", normalized_all_camps)

    @classmethod
    def standard(cls) -> Board:
        """Create the standard 121-cell Chinese Checkers board.

        The board uses axial hex-grid coordinates. The playable area consists
        of a radius-four central hexagon and six four-row triangular camps. RED
        and BLUE occupy opposite camps.
        """

        center = {
            (q, r)
            for q in range(-4, 5)
            for r in range(-4, 5)
            if max(abs(q), abs(r), abs(q + r)) <= 4
        }

        first_camp = {
            (4 + depth, row)
            for depth in range(1, 5)
            for row in range(-4, 1 - depth)
        }

        camps = []
        current_camp = first_camp
        for _ in range(6):
            camps.append(frozenset(current_camp))
            current_camp = {
                _rotate_clockwise(position) for position in current_camp
            }

        cells = frozenset(center | set().union(*camps))
        if len(cells) != 121 or any(len(camp) != 10 for camp in camps):
            raise AssertionError("The standard board geometry has an invalid size.")

        return cls(
            cells=cells,
            home_camps={Player.RED: camps[0], Player.BLUE: camps[3]},
            camps=tuple(camps),
        )

    def home_camp(self, player: Player) -> frozenset[Coordinate]:
        """Return the player's starting camp."""

        return self.home_camps[player]

    def goal_camp(self, player: Player) -> frozenset[Coordinate]:
        """Return the camp opposite the player's starting camp."""

        return self.home_camps[_other_player(player)]

    def neighbors(self, position: Coordinate) -> tuple[Coordinate, ...]:
        """Return playable cells adjacent to a position in stable order."""

        if position not in self.cells:
            raise ValueError(f"Position {position!r} is not on the board.")

        return tuple(
            neighbor
            for direction in _DIRECTIONS
            if (neighbor := _add(position, direction)) in self.cells
        )

    def moves_for_piece(
        self,
        start: Coordinate,
        occupied: frozenset[Coordinate] | set[Coordinate],
    ) -> tuple[Move, ...]:
        """Generate all distinct destinations for one piece.

        A piece may move to an adjacent empty cell or make one or more jumps.
        A jump passes over an occupied adjacent cell and lands in the empty cell
        immediately beyond it. The returned jump path uses one canonical path
        per destination; different paths to the same final position produce the
        same resulting game state.

        Args:
            start: The piece's current coordinate.
            occupied: Every occupied coordinate in the current position.

        Returns:
            Moves for the piece in deterministic generation order.

        Raises:
            ValueError: If the piece or an occupied position is off the board.
        """

        occupied = frozenset(occupied)
        if start not in self.cells:
            raise ValueError(f"Position {start!r} is not on the board.")
        if start not in occupied:
            raise ValueError("The piece's start position must be occupied.")
        if not occupied <= self.cells:
            raise ValueError("Occupied positions must be playable cells.")

        other_pieces = occupied - {start}
        moves: dict[Coordinate, Move] = {}

        for neighbor in self.neighbors(start):
            if neighbor not in other_pieces:
                moves[neighbor] = Move(start, neighbor, (neighbor,))

        visited = {start}
        frontier = deque([(start, ())])

        while frontier:
            current, path = frontier.popleft()
            for direction in _DIRECTIONS:
                midpoint = _add(current, direction)
                landing = _add(midpoint, direction)
                if (
                    midpoint in other_pieces
                    and landing in self.cells
                    and landing not in other_pieces
                    and landing not in visited
                ):
                    visited.add(landing)
                    jump_path = path + (landing,)
                    moves.setdefault(
                        landing, Move(start, landing, jump_path)
                    )
                    frontier.append((landing, jump_path))

        return tuple(moves.values())


@dataclass(frozen=True)
class GameState:
    """An immutable two-player position and whose turn is next."""

    board: Board
    pieces: Mapping[Player, frozenset[Coordinate]]
    current_player: Player = Player.RED
    turn_number: int = 0

    def __post_init__(self) -> None:
        normalized_pieces = {
            player: frozenset(positions)
            for player, positions in self.pieces.items()
        }
        if set(normalized_pieces) != set(PLAYERS):
            raise ValueError("A game state needs pieces for RED and BLUE.")

        all_positions = set().union(*normalized_pieces.values())
        if any(
            not positions <= self.board.cells
            for positions in normalized_pieces.values()
        ):
            raise ValueError("Every piece must be on a playable cell.")
        if len(all_positions) != sum(
            len(positions) for positions in normalized_pieces.values()
        ):
            raise ValueError("Pieces may not overlap.")
        if self.turn_number < 0:
            raise ValueError("The turn number cannot be negative.")

        object.__setattr__(self, "pieces", MappingProxyType(normalized_pieces))

    @classmethod
    def initial(
        cls,
        board: Board | None = None,
        first_player: Player = Player.RED,
    ) -> GameState:
        """Create the standard opening position."""

        board = board or Board.standard()
        return cls(
            board=board,
            pieces={
                Player.RED: board.home_camp(Player.RED),
                Player.BLUE: board.home_camp(Player.BLUE),
            },
            current_player=first_player,
        )

    @property
    def occupied(self) -> frozenset[Coordinate]:
        """Return all occupied positions."""

        return frozenset().union(*self.pieces.values())

    @property
    def winner(self) -> Player | None:
        """Return the winner once all of a player's pieces fill its goal camp."""

        for player in PLAYERS:
            if self.board.goal_camp(player) <= self.pieces[player]:
                return player
        return None

    @property
    def is_game_over(self) -> bool:
        """Return whether a player has filled their goal camp."""

        return self.winner is not None

    def legal_moves(self, player: Player | None = None) -> tuple[Move, ...]:
        """Return legal moves for the requested player.

        Args:
            player: The player to move. Defaults to ``current_player``. Passing
                another player is useful for analysis, but does not change the
                turn stored in the state.

        Returns:
            One canonical move for each reachable destination.
        """

        if self.is_game_over:
            return ()

        player = player or self.current_player
        occupied = self.occupied
        goal_camp = self.board.goal_camp(player)
        moves: list[Move] = []

        for start in sorted(self.pieces[player]):
            for move in self.board.moves_for_piece(start, occupied):
                if start in goal_camp and move.end not in goal_camp:
                    continue
                moves.append(move)

        return tuple(moves)

    def apply_move(self, move: Move) -> GameState:
        """Apply a legal move and return the next immutable game state.

        Raises:
            IllegalMoveError: If the game is over or the move is not legal for
                the current player.
        """

        if self.is_game_over:
            raise IllegalMoveError("The game is already over.")
        if move not in self.legal_moves():
            raise IllegalMoveError(f"Illegal move: {move!r}")

        updated_positions = set(self.pieces[self.current_player])
        updated_positions.remove(move.start)
        updated_positions.add(move.end)
        updated_pieces = dict(self.pieces)
        updated_pieces[self.current_player] = frozenset(updated_positions)

        return GameState(
            board=self.board,
            pieces=updated_pieces,
            current_player=_other_player(self.current_player),
            turn_number=self.turn_number + 1,
        )


_DIRECTIONS: tuple[Coordinate, ...] = (
    (1, 0),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (0, -1),
    (1, -1),
)


def _add(first: Coordinate, second: Coordinate) -> Coordinate:
    return first[0] + second[0], first[1] + second[1]


def _distance(first: Coordinate, second: Coordinate) -> int:
    delta = (first[0] - second[0], first[1] - second[1])
    return max(abs(delta[0]), abs(delta[1]), abs(delta[0] + delta[1]))


def _rotate_clockwise(position: Coordinate) -> Coordinate:
    return -position[1], position[0] + position[1]


def _other_player(player: Player) -> Player:
    return Player.BLUE if player is Player.RED else Player.RED
