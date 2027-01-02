from functools import lru_cache

import torch

from connect4 import COLS, Connect4
from net import Net


@torch.no_grad()
def evaluate(model: Net) -> float:
    """Return the average policy probability assigned to optimal moves."""
    model.eval()

    dataset = load_benchmark()
    optimal = []

    # Filter out boards where all legal moves have the same optimal outcome
    filtered_dataset = []
    for board, scores in dataset:
        best_score = max(x for x in scores if x is not None)

        best_moves = set()
        for move, score in enumerate(scores):
            if score is not None and _same_sign(score, best_score):
                best_moves.add(move)

        legal_move_count = sum(score is not None for score in scores)
        if len(best_moves) == legal_move_count:
            continue

        optimal.append([move in best_moves for move in range(COLS)])

        filtered_dataset.append((board, scores))

    # Compute policy
    x = model.encode([board for board, _ in filtered_dataset])
    p, _ = model(x)

    # Mask illegal moves before softmax
    legal_mask = torch.tensor(
        [[score is not None for score in scores] for _, scores in filtered_dataset],
        dtype=torch.bool,
        device=p.device,
    )
    p = torch.softmax(p.masked_fill(~legal_mask, -torch.inf), dim=1)

    # Score the probabilities assigned to the optimal moves
    optimal_mask = torch.tensor(optimal, dtype=torch.float32, device=p.device)
    score = (p * optimal_mask).sum(dim=1).mean().item()

    return score


def _same_sign(a: float, b: float) -> bool:
    return (a > 0) == (b > 0) and (a < 0) == (b < 0)


@lru_cache(maxsize=1)
def load_benchmark(
    path: str = "benchmark.tsv",
) -> list[tuple[Connect4, list[int | None]]]:
    dataset = []

    with open(path) as f:
        for line in f:
            position, *values = line.strip().split("\t")

            board = Connect4()
            for move in position:
                board.make_move(int(move) - 1)

            scores = [None if v == "X" else int(v) for v in values]
            dataset.append((board, scores))

    return dataset
