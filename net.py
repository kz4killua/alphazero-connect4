import numpy as np
import torch
from torch import Tensor, nn

from connect4 import COLS, ROWS, Connect4

# Maps each (row, col) of an encoded plane to its bitboard bit.
ENCODER_BIT_INDEX = np.array(
    [
        [(ROWS + 1) * col + (ROWS - 1 - row) for col in range(COLS)]
        for row in range(ROWS)
    ],
    dtype=np.uint64,
)


class Net(nn.Module):
    """A policy-value network."""

    def __init__(self, hidden_dim: int):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Conv2d(2, hidden_dim, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
        )
        self.p_head = nn.Sequential(
            nn.Linear(hidden_dim * ROWS * COLS, COLS),
        )
        self.v_head = nn.Sequential(
            nn.Linear(hidden_dim * ROWS * COLS, 1),
            nn.Tanh(),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self, boards: list[Connect4]) -> Tensor:
        """
        Encode a list of Connect 4 boards as a
        (B, 2, ROWS, COLS) tensor.

        The tensor contains two planes in each batch, each
        plane being a ROWS x COLS occupancy grid:
           - Plane 0 represents the current player's pieces.
           - Plane 1 represents the other player's pieces.
        """
        bitboards = np.array(
            [(b.bb_0, b.bb_1) if b.turn == 0 else (b.bb_1, b.bb_0) for b in boards],
            dtype=np.uint64,
        )
        x = (bitboards[:, :, None, None] >> ENCODER_BIT_INDEX) & 1
        return torch.from_numpy(x.astype(np.float32)).to(self.device)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.trunk(x)
        p = self.p_head(x)
        v = self.v_head(x)
        return p, v
