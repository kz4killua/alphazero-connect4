import random
from collections import deque
from collections.abc import Generator

import torch
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer

from connect4 import COLS, Connect4
from net import Net
from search import monte_carlo_tree_search


def train(
    num_rounds: int,
    num_games_per_round: int = 100,
    buffer_size: int = 42 * 100 * 10,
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
        for history in generate_self_play_games(model, num_games_per_round):
            buffer.extend(history)

        train_model(model, optimizer, buffer, num_batches_per_round, batch_size)

    return model


@torch.no_grad()
def generate_self_play_games(model: Net, n: int) -> list[list[tuple]]:
    """Returns a list of all (s, π, z) from `n` self-play games."""
    model.eval()

    pending = {}
    for id in range(n):
        g = generate_self_play_game()
        b = next(g)
        pending[id] = (g, b)

    results = {}
    while pending:
        xs = torch.stack([model.encode(b) for (_, b) in pending.values()], dim=0)
        ps, vs = model(xs)

        for i, id in enumerate(list(pending.keys())):
            g, b = pending[id]

            p = ps[i]
            v = vs[i]

            # Mask out illegal moves, then apply softmax
            legal_moves = list(b.get_legal_moves())
            mask = torch.ones(COLS, dtype=torch.bool, device=p.device)
            mask[legal_moves] = False
            p = p.masked_fill(mask, -torch.inf)
            p = torch.softmax(p, dim=0)

            p = p.tolist()
            v = v.item()

            # Send results to the generator
            try:
                pending[id] = (g, g.send((p, v)))
            except StopIteration as e:
                results[id] = e.value
                del pending[id]

    return list(results.values())


def generate_self_play_game() -> Generator[
    Connect4, tuple[list[float], float], list[tuple]
]:
    """Returns a list of all (s, π, z) from a single self-play game."""
    board = Connect4()

    history = []
    while board.result is None:
        s = board.copy()
        π = yield from monte_carlo_tree_search(board)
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
