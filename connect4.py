from enum import IntEnum

ROWS = 6
COLS = 7

SYMBOLS = ("X", "O")


class Connect4Result(IntEnum):
    DRAW = 0
    P0_WIN = +1
    P1_WIN = -1


class Connect4:
    """Connect 4 game mechanics, implemented with bitboards."""

    def __init__(self, bb_0: int = 0, bb_1: int = 0):
        self.bb_0 = bb_0
        self.bb_1 = bb_1
        self.result: None | Connect4Result = self._check_result()

    def __str__(self) -> str:
        lines = []

        for row in reversed(range(ROWS)):
            cells = []
            for col in range(COLS):
                bit = 1 << (col * (ROWS + 1) + row)
                if self.bb_0 & bit:
                    cells.append(SYMBOLS[0])
                elif self.bb_1 & bit:
                    cells.append(SYMBOLS[1])
                else:
                    cells.append(".")

            lines.append(" ".join(cells))

        lines.append(" ".join(str(col + 1) for col in range(COLS)))
        return "\n".join(lines)

    def make_move(self, col: int):
        """Play a piece in a zero-indexed column and update the game."""
        if not (0 <= col < COLS):
            raise ValueError(f"Column {col} is not valid.")

        if self.result is not None:
            raise ValueError(f"Game has already ended: {self.result}")

        occupied = self.bb_0 | self.bb_1
        if occupied & (1 << ((ROWS + 1) * col + ROWS - 1)):
            raise ValueError(f"Column {col} is not a legal move.")

        bottom = 1 << ((ROWS + 1) * col)
        move = (occupied + bottom) & ~occupied

        if self.turn == 0:
            self.bb_0 |= move
        else:
            self.bb_1 |= move

        self.result = self._check_result()

    def get_legal_moves(self) -> list[int]:
        """Return all column indices that represent legal moves."""
        if self.result is not None:
            return []

        occupied = self.bb_0 | self.bb_1
        return [
            col
            for col in range(COLS)
            if not occupied & (1 << ((ROWS + 1) * col + ROWS - 1))
        ]

    @property
    def turn(self):
        return self.move_count % 2

    @property
    def move_count(self):
        return (self.bb_0 | self.bb_1).bit_count()

    @property
    def winner(self) -> int | None:
        if self.result == Connect4Result.P0_WIN:
            return 0
        if self.result == Connect4Result.P1_WIN:
            return 1
        return None

    def copy(self) -> Connect4:
        return Connect4(self.bb_0, self.bb_1)

    def _check_result(self) -> Connect4Result | None:
        """Check for wins/draws."""
        if self.move_count == 0:
            return None

        previous_turn = 1 - self.turn
        if previous_turn == 0:
            bb = self.bb_0
        else:
            bb = self.bb_1

        for d in (1, 6, 7, 8):
            m = bb & (bb >> d)

            if m & (m >> (2 * d)):
                if previous_turn == 0:
                    return Connect4Result.P0_WIN
                else:
                    return Connect4Result.P1_WIN

        if self.move_count == (ROWS * COLS):
            return Connect4Result.DRAW

        return None
