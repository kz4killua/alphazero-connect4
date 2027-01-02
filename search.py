import math
from collections.abc import Generator

from numpy.random import dirichlet

from connect4 import COLS, Connect4, Connect4Result


def monte_carlo_tree_search(
    board: Connect4,
    num_simulations: int,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
) -> Generator[Connect4, tuple[list[float], float], list[float]]:
    """Yield leaf boards for policy-value evaluation and return a probability distribution (π) over moves."""
    if num_simulations < 2:
        raise ValueError("Monte Carlo Tree Search needs at least 2 simulations.")

    if board.result is not None:
        raise ValueError("Monte Carlo Tree Search cannot be run on a terminal board.")

    root = Node(1.0, board=board)

    for _ in range(num_simulations):
        node = _select(root)

        result = node.board.result
        if result is not None:
            if result == Connect4Result.DRAW:
                v = 0.0
            else:
                v = 1.0 if node.board.winner == node.board.turn else -1.0
        else:
            # Yield the leaf board and wait for its policy priors (p) and value (v)
            p, v = yield node.board
            _expand(node, p, dirichlet_alpha, dirichlet_epsilon)

        _backpropagate(node, v)

    π = [0.0 for _ in range(COLS)]

    for move, child in root.children.items():
        π[move] = child.n

    total = sum(π)
    π = [x / total for x in π]

    return π


class Node:
    """A Monte-Carlo Tree Search node.

    Attributes:
        - parent: Parent node, or None for the root node.
        - children: Child nodes, keyed by the column played to reach them.
        - a: Action (column played) from parent that led to this node, or None for the root node.
        - p: Prior probability of choosing `a` from the parent node.
        - n: Number of visits to this node.
        - w: Total value of all visits, from the perspective of the player to move at this node.
    """

    def __init__(
        self,
        p: float,
        *,
        parent: Node | None = None,
        a: int | None = None,
        board: Connect4 | None = None,
    ):
        if board is None and (parent is None or a is None):
            raise ValueError("Either provide a board, or a parent node + an action.")

        self.parent = parent
        self.children: dict[int, Node] = {}

        self.a = a
        self.p = p
        self.n = 0
        self.w = 0.0

        self._board: None | Connect4 = board

    @property
    def board(self) -> Connect4:
        """Lazily construct and return Connect4 boards."""
        if self._board is not None:
            return self._board

        assert (self.parent is not None) and (self.a is not None)

        self._board = self.parent.board.copy()
        self._board.make_move(self.a)

        return self._board


def _select(node: Node, c: float = math.sqrt(2)) -> Node:
    """Traverse the tree using PUCT until we reach a terminal or unexpanded node."""
    if not node.children:
        return node

    sqrt_term = math.sqrt(node.n)

    best_child = None
    best_score = -math.inf
    for child in node.children.values():
        if child.n != 0:
            exploit_term = -child.w / child.n
        else:
            exploit_term = 0

        explore_term = c * child.p * sqrt_term / (1 + child.n)

        score = exploit_term + explore_term

        if score > best_score:
            best_child, best_score = child, score

    assert best_child is not None
    return _select(best_child, c)


def _expand(
    node: Node, p: list[float], dirichlet_alpha: float, dirichlet_epsilon
) -> None:
    """Add child nodes to the given node."""
    legal_moves = node.board.get_legal_moves()
    priors = [p[col] for col in legal_moves]

    # Add Dirichlet noise to prior probabilities at the root node
    if node.parent is None and dirichlet_epsilon > 0:
        dirichlet_noise = dirichlet([dirichlet_alpha] * len(legal_moves))
        priors = [
            (1 - dirichlet_epsilon) * prior + dirichlet_epsilon * noise
            for prior, noise in zip(priors, dirichlet_noise)
        ]

    for col, prior in zip(legal_moves, priors):
        node.children[col] = Node(prior, parent=node, a=col)


def _backpropagate(node: Node, v: float) -> None:
    """Update the node and its parents with the given value."""
    node.w += v
    node.n += 1

    if node.parent:
        _backpropagate(node.parent, -v)
