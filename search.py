import math

import torch

from connect4 import COLS, Connect4, Connect4Result
from net import Net


@torch.no_grad
def monte_carlo_tree_search(board: Connect4, model: Net, n: int = 100) -> list[float]:
    """Returns a probability distribution (π) over moves."""
    model.eval()

    root = Node(board, 1.0)

    for _ in range(n):
        node = _select(root)

        result = node.board.result
        if result is not None:
            if result == Connect4Result.DRAW:
                v = 0.0
            else:
                v = 1.0 if node.board.winner == node.board.turn else -1.0
        else:
            p, v = _evaluate(node.board, model)
            _expand(node, p)

        _backpropagate(node, v)

    π = [0.0 for _ in range(COLS)]

    for move, child in root.children.items():
        π[move] = child.n

    total = sum(π)
    π = [x / total for x in π]

    return π


class Node:
    """A Monte-Carlo Tree Search node"""

    def __init__(self, board: Connect4, prior: float, parent=None):
        self.board = board
        self.parent = parent
        self.children: dict[int, Node] = {}
        self.prior = prior
        self.n = 0
        self.w = 0.0

    @property
    def is_terminal(self):
        return self.board.result is not None


def _select(node: Node, c: float = math.sqrt(2)) -> Node:
    """Traverse the tree using PUCT until we reach a terminal or unexpanded node."""
    if node.is_terminal or not node.children:
        return node

    total_child_visits = sum(c.n for c in node.children.values())

    scores = {}
    for child in node.children.values():
        if child.n != 0:
            exploit_term = -child.w / child.n
        else:
            exploit_term = 0

        explore_term = c * child.prior * math.sqrt(total_child_visits) / (1 + child.n)

        scores[child] = exploit_term + explore_term

    return _select(max(scores, key=lambda n: scores[n]))


def _expand(node: Node, p: list[float]) -> None:
    """Add child nodes to the given node."""
    for col in node.board.get_legal_moves():
        board = node.board.copy()
        board.play(col)
        node.children[col] = Node(board, p[col], parent=node)


def _backpropagate(node: Node, v: float) -> None:
    """Update the node and its parents with the given value."""
    node.w += v
    node.n += 1

    if node.parent:
        _backpropagate(node.parent, -v)


def _evaluate(board: Connect4, model: Net) -> tuple[list[float], float]:
    """Obtain p and v from the policy-value network."""
    x = model.encode(board).unsqueeze(0)
    p, v = model(x)
    p = p.flatten()

    # Mask out illegal moves, then convert logits to probabilities
    legal_moves = board.get_legal_moves()
    mask = torch.ones(COLS, dtype=torch.bool, device=p.device)
    mask[legal_moves] = False
    p = p.masked_fill(mask, -torch.inf)
    p = torch.softmax(p, dim=0)

    return p.tolist(), v.item()
