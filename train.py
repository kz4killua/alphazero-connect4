import os
import random
from collections import deque
from collections.abc import Generator
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer

from connect4 import COLS, Connect4
from evaluate import evaluate
from net import Net
from search import monte_carlo_tree_search
from utils import get_device, set_seed


def train(
    num_rounds: int,
    model_path: Path,
    *,
    num_games_per_round: int = 100,
    num_simulations_per_move: int = 100,
    hidden_dim: int = 64,
    buffer_size: int = 42 * 100 * 10,
    num_batches_per_round: int = 128,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    dirichlet_alpha: float = 0.3,
    dirichlet_epsilon: float = 0.25,
    device: str = "auto",
    seed: int = 42,
):
    """Trains a policy-value network and saves its best checkpoint to `model_path`."""
    set_seed(seed)

    model_path.parent.mkdir(parents=True, exist_ok=True)

    device: torch.device = get_device() if device == "auto" else torch.device(device)

    model = Net(hidden_dim=hidden_dim)
    model = model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    buffer = deque(maxlen=buffer_size)

    best_evaluation = float("-inf")
    for round in range(1, num_rounds + 1):
        for history in generate_self_play_games(
            model,
            num_games_per_round,
            num_simulations_per_move,
            dirichlet_alpha,
            dirichlet_epsilon,
        ):
            buffer.extend(history)

        train_model(model, optimizer, buffer, num_batches_per_round, batch_size)

        evaluation = evaluate(model)
        print(f"Round {round}: {evaluation:.4f}")

        if evaluation > best_evaluation:
            best_evaluation = evaluation
            save_atomic(
                {
                    "round": round,
                    "evaluation": evaluation,
                    "model_kwargs": {"hidden_dim": hidden_dim},
                    "model_state_dict": model.state_dict(),
                },
                model_path,
            )
            print(f"New best model saved: {evaluation:.4f}")


@torch.no_grad()
def generate_self_play_games(
    model: Net,
    num_games_per_round: int,
    num_simulations_per_move: int,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
) -> list[list[tuple]]:
    """Returns a list of all (s, π, z) from self-play games."""
    model.eval()

    pending = {}
    for game_id in range(num_games_per_round):
        # Set up and initialize the board generators for each game's tree search
        g = generate_self_play_game(
            num_simulations_per_move, dirichlet_alpha, dirichlet_epsilon
        )
        b = next(g)

        pending[game_id] = (g, b)

    results = {}
    while pending:
        # Compute policy (p) and value (v) for all pending boards in a single pass
        boards = [b for (_, b) in pending.values()]

        p, v = model(model.encode(boards))

        legal_mask = [[False] * COLS for _ in boards]
        for i, b in enumerate(boards):
            for c in b.get_legal_moves():
                legal_mask[i][c] = True

        legal_mask = torch.tensor(legal_mask, dtype=torch.bool, device=p.device)

        p = torch.softmax(p.masked_fill(~legal_mask, -torch.inf), dim=1).tolist()
        v = v.flatten().tolist()

        # Send the results for each board to its generator
        for i, game_id in enumerate(list(pending.keys())):
            g, _ = pending[game_id]

            p_i = p[i]
            v_i = v[i]

            try:
                pending[game_id] = (g, g.send((p_i, v_i)))
            except StopIteration as e:
                results[game_id] = e.value
                del pending[game_id]

    return list(results.values())


def generate_self_play_game(
    num_simulations_per_move: int, dirichlet_alpha: float, dirichlet_epsilon: float
) -> Generator[Connect4, tuple[list[float], float], list[tuple]]:
    """Returns a list of all (s, π, z) from a single self-play game."""
    board = Connect4()

    # Seed the game with a random, non-terminal opening sequence
    random_move_count = random.randint(0, 6)
    for _ in range(random_move_count):
        board.make_move(random.choice(board.get_legal_moves()))

    # Simulate the game until it ends
    history = []
    while board.result is None:
        s = board.copy()
        π = yield from monte_carlo_tree_search(
            board, num_simulations_per_move, dirichlet_alpha, dirichlet_epsilon
        )
        board.make_move(random.choices(range(len(π)), weights=π)[0])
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

    ss = []
    πs = []
    zs = []

    for s, π, z in buffer:
        ss.append(s)
        πs.append(π)
        zs.append(z)

    x = model.encode(ss)
    π = torch.tensor(πs, dtype=torch.float32, device=x.device)
    z = torch.tensor(zs, dtype=torch.float32, device=x.device)

    for _ in range(num_batches):
        batch = torch.randint(
            low=0, high=len(buffer), size=(batch_size,), device=x.device
        )

        batch_x = x[batch]
        batch_π = π[batch]
        batch_z = z[batch]

        # Connect 4 is horizontally symmetric, so we randomly flip training examples
        flip_mask = torch.rand(batch_x.shape[0], device=batch_x.device) < 0.5
        batch_x[flip_mask] = batch_x[flip_mask].flip(dims=(-1,))
        batch_π[flip_mask] = batch_π[flip_mask].flip(dims=(-1,))

        # Run the forward and backward passes
        batch_p, batch_v = model(batch_x)

        loss = F.cross_entropy(batch_p, batch_π) + F.mse_loss(
            batch_v.squeeze(-1), batch_z
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def save_atomic(data, path: Path):
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(data, tmp_path)
    os.replace(tmp_path, path)
