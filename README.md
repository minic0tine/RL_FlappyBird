# Flappy Bird Reinforcement Learning

Tabular reinforcement learning on a custom Pygame version of Flappy Bird. Model-free agents learn by playing. Their experience is then used to estimate a model of the game, which Value Iteration and Policy Iteration solve.

| Algorithm | Type | Code |
| :--- | :--- | :--- |
| Q-Learning | Model-free | `agents/q_learning.py` |
| SARSA | Model-free | `agents/sarsa.py` |
| Monte Carlo control | Model-free | `agents/mc.py` |
| Value Iteration | Model-based | `agents/model_base.py` |
| Policy Iteration | Model-based | `agents/model_base.py` |

## Quick start

```bash
git clone https://github.com/minic0tine/RL_FlappyBird.git
cd RL_FlappyBird
pip install -r requirements.txt
python train.py
```

`train.py` runs the full pipeline:

1. Trains the three model-free agents for 50,000 episodes each.
2. Plays 5,000 more episodes with the best agent to collect transitions.
3. Builds a transition and reward model from that data.
4. Runs Value Iteration and Policy Iteration on the model and evaluates both.

The dataset and policies are saved to `results/`. To repeat only the model-based part, run `python train_vi_pi.py`, which needs `results/dataset.pkl` from `train.py`.

## Environment

- **State:** vertical velocity, horizontal distance to the next pipe, and vertical distance to the centre of the gap, discretized into 8×8×8 bins
- **Actions:** do nothing or flap
- **Rewards per step:** +0.2 for surviving, up to +3 for staying near the centre of the gap, +20 for passing a pipe, and −5 for a crash

The game uses easy settings: a 400-pixel gap in a 600-pixel window, light gravity and slow pipes.

Default hyperparameters: α = 0.15, γ = 0.98, and ε decaying from 1.0 to 0.01 by a factor of 0.99985 per episode.

## Project structure

```text
├── agents/                # The five algorithms
├── utils/                 # State discretization, dataset and evaluation
├── flappybird_env.py      # Pygame environment
├── train.py               # Full training pipeline
├── train_vi_pi.py         # Model-based part only
├── visualize_result.py    # Charts
└── parameter_tables.py    # Hyperparameter tables
```

## Known limitations

- `train.py` currently updates the SARSA agent with the Q-Learning rule, because `SarsaAgent` inherits from `QAgent` and the `QAgent` branch is checked first.
- `visualize_result.py` and `parameter_tables.py` use example values written in the code. They do not load the output of `train.py`, so their charts are not measured results.
