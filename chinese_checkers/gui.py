"""Tkinter desktop interface for playing Chinese Checkers against the agent."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import tkinter as tk

from .agent import MinimaxAgent
from .engine import Board, Coordinate, GameState, IllegalMoveError, Move, Player


@dataclass
class GameSession:
    """Coordinate human moves, agent moves, and the current game state."""

    state: GameState = field(default_factory=GameState.initial)
    human_player: Player = Player.RED
    agent: MinimaxAgent | None = None
    selected_start: Coordinate | None = None

    def __post_init__(self) -> None:
        if self.agent is None:
            self.agent = MinimaxAgent(_other_player(self.human_player))
        if self.agent.player is self.human_player:
            raise ValueError("The agent and human must control different players.")

    @property
    def is_human_turn(self) -> bool:
        """Return whether the human can currently interact with the board."""

        return not self.state.is_game_over and self.state.current_player is self.human_player

    @property
    def is_agent_turn(self) -> bool:
        """Return whether the agent should choose the next move."""

        return not self.state.is_game_over and self.state.current_player is self.agent.player

    @property
    def selected_moves(self) -> tuple[Move, ...]:
        """Return legal moves from the currently selected piece."""

        if self.selected_start is None or not self.is_human_turn:
            return ()
        return tuple(
            move
            for move in self.state.legal_moves()
            if move.start == self.selected_start
        )

    @property
    def selected_destinations(self) -> frozenset[Coordinate]:
        """Return destinations available from the selected piece."""

        return frozenset(move.end for move in self.selected_moves)

    def select_piece(self, position: Coordinate) -> tuple[Move, ...]:
        """Select a human piece and return its legal moves.

        Selecting an invalid or immobile position clears the current selection.
        """

        if not self.is_human_turn or position not in self.state.pieces[self.human_player]:
            self.clear_selection()
            return ()

        moves = tuple(
            move
            for move in self.state.legal_moves()
            if move.start == position
        )
        self.selected_start = position if moves else None
        return moves

    def clear_selection(self) -> None:
        """Clear the selected human piece."""

        self.selected_start = None

    def play_human_move(self, destination: Coordinate) -> Move:
        """Apply the selected human move to a destination.

        Raises:
            IllegalMoveError: If no piece is selected or the destination is not
                reachable from the selected piece.
        """

        move = next(
            (move for move in self.selected_moves if move.end == destination),
            None,
        )
        if move is None:
            raise IllegalMoveError("The selected piece cannot move there.")

        self.state = self.state.apply_move(move)
        self.clear_selection()
        return move

    def play_agent_move(self) -> Move:
        """Ask the agent for a move and apply it to the session.

        Raises:
            IllegalMoveError: If the game is over or the agent has no legal
                move.
            ValueError: If it is not the agent's turn.
        """

        if not self.is_agent_turn:
            if self.state.is_game_over:
                raise IllegalMoveError("The game is already over.")
            raise ValueError("It is not the agent's turn.")

        move = self.agent.choose_move(self.state)
        self.state = self.state.apply_move(move)
        return move

    def reset(self) -> None:
        """Reset the session to its opening position."""

        self.state = GameState.initial(
            board=self.state.board,
            first_player=self.human_player,
        )
        self.clear_selection()


class ChineseCheckersApp:
    """Render and control a human-vs-agent Chinese Checkers game."""

    _BACKGROUND = "#f7f3ea"
    _RED = "#d9534f"
    _BLUE = "#4285c5"
    _RED_CAMP = "#f9d8d6"
    _BLUE_CAMP = "#d9e8f8"
    _NEUTRAL_CAMP = "#e8e1d5"
    _CAMP_COLORS = (
        "#edaaaa",
        "#f2bd72",
        "#f4dc85",
        "#b8d99b",
        "#a8c9e8",
        "#bea4df",
    )
    _HIGHLIGHT = "#d69e2e"
    _DESTINATION = "#2f855a"

    def __init__(
        self,
        root: tk.Tk,
        session: GameSession | None = None,
    ) -> None:
        self.root = root
        self.root.title("Chinese Checkers")
        self.root.minsize(640, 560)
        self.session = session or GameSession()
        self.status = tk.StringVar()
        self.canvas = tk.Canvas(
            root,
            background=self._BACKGROUND,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 4))
        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<Button-1>", self._on_click)

        controls = tk.Frame(root, background=self._BACKGROUND)
        controls.pack(fill=tk.X, padx=12, pady=(4, 12))
        tk.Label(
            controls,
            textvariable=self.status,
            background=self._BACKGROUND,
            anchor=tk.W,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(controls, text="New Game", command=self._new_game).pack(
            side=tk.RIGHT
        )

        self._cell_centers: dict[Coordinate, tuple[float, float]] = {}
        self._hole_radius = 8.0
        self._redraw()

    def _on_resize(self, _event: tk.Event) -> None:
        self._redraw()

    def _redraw(self) -> None:
        self.canvas.delete("all")
        board = self.session.state.board
        width = max(self.canvas.winfo_width(), 640)
        height = max(self.canvas.winfo_height(), 500)
        unit_positions = {
            position: _axial_to_unit(position) for position in board.cells
        }
        min_x = min(position[0] for position in unit_positions.values())
        max_x = max(position[0] for position in unit_positions.values())
        min_y = min(position[1] for position in unit_positions.values())
        max_y = max(position[1] for position in unit_positions.values())
        scale = min(
            (width - 48) / (max_x - min_x),
            (height - 48) / (max_y - min_y),
        )
        center_x = width / 2 - ((min_x + max_x) / 2) * scale
        center_y = height / 2 - ((min_y + max_y) / 2) * scale
        self._hole_radius = max(5.0, min(14.0, scale * 0.24))
        self._cell_centers = {
            position: (
                center_x + unit[0] * scale,
                center_y + unit[1] * scale,
            )
            for position, unit in unit_positions.items()
        }

        selected = self.session.selected_start
        destinations = self.session.selected_destinations
        for position in sorted(board.cells):
            x, y = self._cell_centers[position]
            fill = self._camp_fill(board, position)

            outline = "#9a8f80"
            outline_width = 1
            if position in destinations:
                outline = self._DESTINATION
                outline_width = 3
            if position == selected:
                outline = self._HIGHLIGHT
                outline_width = 4
            self.canvas.create_oval(
                x - self._hole_radius,
                y - self._hole_radius,
                x + self._hole_radius,
                y + self._hole_radius,
                fill=fill,
                outline=outline,
                width=outline_width,
            )

        piece_radius = self._hole_radius * 0.82
        for player, color in ((Player.RED, self._RED), (Player.BLUE, self._BLUE)):
            for position in sorted(self.session.state.pieces[player]):
                x, y = self._cell_centers[position]
                outline = self._HIGHLIGHT if position == selected else "#4a4035"
                width = 3 if position == selected else 1
                self.canvas.create_oval(
                    x - piece_radius,
                    y - piece_radius,
                    x + piece_radius,
                    y + piece_radius,
                    fill=color,
                    outline=outline,
                    width=width,
                )

        self._update_status()

    def _on_click(self, event: tk.Event) -> None:
        if not self.session.is_human_turn:
            return

        position = self._position_at(event.x, event.y)
        if position is None:
            return

        if position in self.session.selected_destinations:
            move = self.session.play_human_move(position)
            self._redraw()
            if self.session.state.winner is None:
                self.status.set(
                    f"You moved {move.start} to {move.end}. Agent is thinking..."
                )
                self.root.after(50, self._play_agent_turn)
            return

        moves = self.session.select_piece(position)
        if moves:
            self.status.set(
                f"Selected {position}. Choose one of {len(moves)} highlighted destinations."
            )
        else:
            self.session.clear_selection()
        self._redraw()

    def _position_at(self, x: float, y: float) -> Coordinate | None:
        if not self._cell_centers:
            return None

        position, center = min(
            self._cell_centers.items(),
            key=lambda item: (item[1][0] - x) ** 2 + (item[1][1] - y) ** 2,
        )
        if math.hypot(center[0] - x, center[1] - y) <= self._hole_radius * 1.8:
            return position
        return None

    def _play_agent_turn(self) -> None:
        if not self.session.is_agent_turn:
            self._redraw()
            return

        try:
            move = self.session.play_agent_move()
        except (IllegalMoveError, ValueError) as error:
            self.status.set(str(error))
            return

        self._redraw()
        if self.session.state.winner is None:
            self._update_status()
        else:
            self._update_status()
        self.status.set(f"Agent moved {move.start} to {move.end}. {self.status.get()}")

    def _camp_fill(self, board: Board, position: Coordinate) -> str:
        if board.camps:
            for camp, color in zip(board.camps, self._CAMP_COLORS):
                if position in camp:
                    return color
        if position in board.home_camp(Player.RED):
            return self._RED_CAMP
        if position in board.home_camp(Player.BLUE):
            return self._BLUE_CAMP
        return self._NEUTRAL_CAMP

    def _new_game(self) -> None:
        self.session.reset()
        self._redraw()

    def _update_status(self) -> None:
        winner = self.session.state.winner
        if winner is self.session.human_player:
            self.status.set("You win! Click New Game to play again.")
        elif winner is not None:
            self.status.set("The agent wins. Click New Game to play again.")
        elif self.session.is_human_turn:
            self.status.set("Your turn: click one of your pieces.")
        else:
            self.status.set("Agent's turn.")


def _axial_to_unit(position: Coordinate) -> tuple[float, float]:
    """Convert axial coordinates to a regular hexagonal star-board layout."""

    q, r = position
    return q / 2 + r, (math.sqrt(3) / 2) * q


def _other_player(player: Player) -> Player:
    return Player.BLUE if player is Player.RED else Player.RED


def run() -> None:
    """Launch the Chinese Checkers desktop application."""

    root = tk.Tk()
    ChineseCheckersApp(root)
    root.mainloop()


if __name__ == "__main__":
    run()
