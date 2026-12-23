import torch
from torch import Tensor, nn

from connect4 import COLS, ROWS, Connect4


class Net(nn.Module):
    def __init__(self, hidden_dim: int = 16):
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

    def encode(self, board: Connect4) -> Tensor:
        """
        Encode a Connect 4 board as a (2, ROWS, COLS) tensor.

        The tensor contains two planes, each a ROWS x COLS
        occupancy grid:
           - Plane 0 represents the current player's pieces.
           - Plane 1 represents the other player's pieces.
        """
        plane_0 = board.bb_0 if board.turn == 0 else board.bb_1
        plane_1 = board.bb_1 if board.turn == 0 else board.bb_0

        x = [[[0] * COLS for _ in range(ROWS)] for _ in range(2)]

        for col in range(COLS):
            for row in range(ROWS):
                bit = 1 << ((ROWS + 1) * col + row)

                x[0][ROWS - 1 - row][col] = bool(plane_0 & bit)
                x[1][ROWS - 1 - row][col] = bool(plane_1 & bit)

        return torch.tensor(x, dtype=torch.float32)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.trunk(x)
        p = self.p_head(x)
        v = self.v_head(x)
        return p, v
