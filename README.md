# Quoridor: training compute vs search compute

This is group 21's final project for SYDE 522. A game-playing agent can spend its compute before
the game by training a model, or during the game by searching ahead every move. We wanted to know
how much of one you can swap for the other, so we built a small version of Quoridor (a 5x5 board
with 3 walls each) and measured it, roughly following what Jones did for Hex.

## The agents

1. The random agent picks any legal move, and we use it as a baseline.
2. Plain MCTS searches with random rollouts. It does no training, so all its work happens during
   the game.
3. The MLP is trained to copy MCTS's moves. All its work happens before the game, and during play
   it just looks at the board once. A random forest version is in there too, to see how much
   the model type matters. The milestone planned a single decision tree, but that played no
   better than random, so we swapped in a forest.
4. Guided MCTS asks the trained MLP for advice. The MLP tells the search which moves look
   promising, so the work is split between the two.

Compute is counted in calls to `apply_move` and `path_exists`. Every agent has to go through
those two engine functions, so the numbers come out the same on any machine. Network training and
inference are counted separately in FLOPs.

## The experiment

The main result is a grid. Training budgets are 0, 500, 1,500, 4,500 and 13,500 labeled
positions, and search budgets are 1, 8, 64 and 512 simulations per move. That's 20 agents, and
each one plays 100 games against plain MCTS at 64 simulations (the anchor). Each agent moves
first in half of those games. Scores get converted to Elo with the anchor at 0. Every trained
level gets trained 3 times with different seeds and the results are averaged, so nothing rides
on one lucky network.

## What we found

- More training means less search needed. Plain MCTS needs about 57 simulations per move to
  play as well as the anchor. With the MLP guiding it, that drops to about 21 with 1,500
  training positions and about 11 with 4,500, and 13,500 positions doesn't need any search.
- Jones saw about 15x less search per 10x more training on Hex. Ours is somewhere between
  4x and 9x per 10x, depending on which training levels you measure between.
- Too little training doesn't help. The 500-position MLP needs about 82 simulations to match
  the anchor, a bit worse than no model at all, though that gap is within the noise.
- The 13,500-position MLP beats the anchor with no search at all, in all 3 seeds (+100 Elo on
  average). That still cost about 99 million engine calls to generate the data, which is
  around 22,000 moves' worth of the anchor's search.
- The model type matters. Trained on the same data, the forest copies MCTS a bit better than
  the MLP (0.51 vs 0.48 test accuracy) and plays a lot better on its own, scoring 0.70 against
  the anchor where the MLP scored 0.42.

The error bars cover both game luck and training luck, since they come from the spread
between seeds. Training luck is real: the 13,500-position MLP alone ranged from +28 to +156
Elo across its 3 seeds. One thing we can't fully explain is that the MLP trained on all 14,719
training positions in section 5 scored only 0.42 against the anchor, below all three
13,500-position ones, so training luck might be even bigger than 3 seeds show.

## Testing setup

The training data comes from 540 games of MCTS playing itself. Positions from the same game
look almost identical, so every split keeps whole games together. 20% of the games are held out
as a test set, and the MLP's `alpha` and the forest's `max_depth` are picked with 5-fold
cross-validation on the rest (`GroupKFold`). The test set only gets used once at the end.

## Running it

Everything is in `Quoridor.ipynb`. Use a Python environment with numpy, scikit-learn and
matplotlib, then Restart & Run All. The grid runs its agents in parallel, and each
one gets its own CPU core.

The first run takes about two hours. The games and the grid results get cached
(`mcts_data.npz` and `grid_results.json`), so later runs take about 15 minutes. Delete
`grid_results.json` to rerun the grid.

Course handouts and submitted PDFs are gitignored.
