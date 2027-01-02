from pathlib import Path

import torch

from connect4 import COLS, SYMBOLS, Connect4, Connect4Result
from net import Net
from search import monte_carlo_tree_search
from utils import get_device, set_seed


def play(
    model_path: Path,
    *,
    second: bool = False,
    num_simulations_per_move: int = 100,
    device: str = "auto",
    seed: int = 42,
):
    """Play a game against a trained model."""
    set_seed(seed)

    device: torch.device = get_device() if device == "auto" else torch.device(device)

    data = torch.load(model_path, map_location=device, weights_only=True)
    model = Net(**data["model_kwargs"])
    model.load_state_dict(data["model_state_dict"])
    model = model.to(device)
    model.eval()

    board = Connect4()
    player = 1 if second else 0

    print(f"Enter a column number (1–{COLS}).", end="\n\n")
    while board.result is None:
        print(board, end="\n\n")

        if board.turn == player:
            move = get_player_move(board)
            print()
        else:
            move = get_model_move(board, model, num_simulations_per_move)
            print(f"AI move ({SYMBOLS[board.turn]}): {move + 1}", end="\n\n")

        board.make_move(move)

    print(board, end="\n\n")

    if board.result == Connect4Result.DRAW:
        print("Result: Draw")
    elif board.winner == player:
        print("Result: You win")
    else:
        print("Result: AI wins")


def get_player_move(board: Connect4) -> int:
    legal_moves = {str(col + 1): col for col in board.get_legal_moves()}

    while True:
        choice = input(f"Your move ({SYMBOLS[board.turn]}): ").strip()
        if choice in legal_moves:
            return legal_moves[choice]

        print(f"Choose an open column (1–{COLS}).")


@torch.inference_mode()
def get_model_move(board: Connect4, model: Net, num_simulations: int) -> int:
    g = monte_carlo_tree_search(board, num_simulations, 0.0, 0.0)

    try:
        b = next(g)
        while True:
            p, v = model(model.encode([b]))

            # Filter out illegal moves before applying softmax
            legal_mask = torch.zeros(COLS, dtype=torch.bool, device=p.device)
            legal_mask[b.get_legal_moves()] = True
            p = torch.softmax(p[0].masked_fill(~legal_mask, -torch.inf), dim=0)

            b = g.send((p.tolist(), v.item()))

    except StopIteration as e:
        π = e.value
        return max(range(len(π)), key=π.__getitem__)
