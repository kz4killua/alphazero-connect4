# AlphaZero Connect 4
An [AlphaZero](https://arxiv.org/abs/1712.01815)-style reinforcement learning agent that learns Connect 4 entirely via self-play.

This project ships with a pretrained policy-value network at `models/default.pt`. On my evaluation dataset, the default agent (policy-value network + Monte Carlo Tree Search) picks optimal moves ~90% of the time. 

For an extra challenge, I decided to keep the pretrained network under 100K parameters. Connect 4 is a simple game, and I'm convinced that you don't need millions of parameters to train a decent model. Also, I am [GPU-poor](https://ai-slang.com/terms/gpu-rich-gpu-poor). 

## Setup
1. Clone this repository to your local machine.
2. Install uv using the instructions [here](https://docs.astral.sh/uv/getting-started/installation/).
3. Navigate to the project directory in your terminal.
4. Install dependencies using `uv sync`.

## Train
The `train` command trains a policy-value network using self-play. Here is an example command:

```
uv run main.py train 10000 model.pt
```

This command trains a network for 10,000 rounds. In each round, the program generates self-play games, trains the network, evaluates its policy (without Monte Carlo Tree Search), and saves each new best checkpoint to `model.pt`.

For the full list of arguments and options, run `uv run main.py train --help`.

## Play
To play against the default model, run:

```
uv run main.py play models/default.pt
```

This command starts a CLI Connect 4 game against the network saved to `models/default.pt`. You can pass the `--second` option to play as the second player. 

For the full list of arguments and options, run `uv run main.py play --help`.

## References
- [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815)
- [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270)

## Credits
Thanks to Pascal Pons for his [benchmark datasets](https://blog.gamesolver.org/solving-connect-four/02-test-protocol/), which I used for evaluation, and his [tutorial](https://blog.gamesolver.org/solving-connect-four/06-bitboard/), which I referenced for the bitboard implementation.
