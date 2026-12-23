import random
from collections import deque

import torch
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer

from connect4 import Connect4
from net import Net
from search import monte_carlo_tree_search


def train(
    num_rounds: int,
    num_games_per_round: int = 100,
    buffer_size: int = 42 * 100 * 3,
    num_batches_per_round: int = 64,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Net:
    """Core training loop. Returns a trained policy-value network."""
    model = Net()
    optimizer = AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    buffer = deque(maxlen=buffer_size)

    for _ in range(1, num_rounds + 1):
        for _ in range(num_games_per_round):
            buffer.extend(generate_self_play_game(model))

        train_model(model, optimizer, buffer, num_batches_per_round, batch_size)

    return model


def generate_self_play_game(model: Net) -> list[tuple]:
    """Returns a list of all (s, π, z) from a single self-play game."""
    board = Connect4()

    history = []
    while board.result is None:
        s = board.copy()
        π = monte_carlo_tree_search(board, model)
        board.play(random.choices(range(len(π)), weights=π)[0])
        history.append((s, π))

    # Propagate the result over all explored states
    winner = board.winner
    if winner is None:
        return [(s, π, 0) for (s, π) in history]

    return [(s, π, +1 if s.turn == winner else -1) for s, π in history]


def train_model(
    model: Net,
    optimizer: Optimizer,
    buffer: deque,
    num_batches: int,
    batch_size: int,
):
    model.train()

    xs = []
    πs = []
    zs = []

    for s, π, z in buffer:
        xs.append(model.encode(s))
        πs.append(π)
        zs.append(z)

    x = torch.stack(xs, dim=0)
    π = torch.tensor(πs, dtype=torch.float32, device=x.device)
    z = torch.tensor(zs, dtype=torch.float32, device=x.device)

    for _ in range(num_batches):
        batch = torch.randint(low=0, high=len(buffer), size=(batch_size,))

        batch_x = x[batch]
        batch_π = π[batch]
        batch_z = z[batch]

        batch_p, batch_v = model(batch_x)

        loss = F.cross_entropy(batch_p, batch_π) + F.mse_loss(
            batch_v.squeeze(-1), batch_z
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
