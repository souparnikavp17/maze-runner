# Maze Runner technical report

## How the agent learns

The 5×5 grid encodes position as 5 × row + column, starting at state 0 and ending at 24. The 25 × 4 NumPy table stores an expected discounted return for each position and action (up, down, left, right). Wall rows remain unused. A blocked move leaves the state unchanged and pays −5. An ordinary move costs 1. Entering the goal pays +100 and ends the episode. These rewards discourage collisions and detours without specifying a route.

Each observed transition updates one entry.

    Q(s,a) ← Q(s,a) + α [r + γ max_b Q(s′,b) − Q(s,a)]

The goal's row stays zero because the episode ends on arrival. The maximum therefore contributes zero on a terminal transition. A learning rate of 0.1 incorporates a tenth of each correction. A discount of 0.95 keeps the goal influential several moves away. The behavior policy takes a uniformly random action with probability ε and otherwise chooses the highest Q-value, breaking ties by action order. ε starts at 1 and is multiplied by 0.995 after each episode down to 0.01, allowing occasional exploration late in training. Each episode allows 200 attempts.

## Evaluation

Training used seed 0 for 2,000 episodes. Mean return rose from −43.22 in the first 100 episodes to 92.79 in the last 100. Mean attempts fell from 51.83 to 8.09 and success rose from 97% to 100%. A high early success rate hides the cost of wandering under the generous step limit.

In a separate 50-attempt demonstration the random policy timed out with −138. The greedy policy reached the goal with +93 in eight moves (seven ordinary moves and one goal). Four right and four down moves are necessary even without walls, proving this route is optimal. A single random replay illustrates behavior but does not estimate the random policy's success probability.

![Policy comparison](before_after.png)
![Rolling 50-episode training means](learning_curves.png)
![Maximum learned action value by cell](q_heatmap.png)

## Controlled experiments

Each setting ran for 1,500 episodes on seeds 0–4 with other defaults held fixed. Percentages pool successes over the first 100 episodes of each seed (500 attempts per setting). Every setting solved the final greedy evaluation in eight moves on all five seeds.

| Parameter | Settings in order | Early success in order |
|---|---|---|
| Learning rate | 0.01 / 0.1 / 0.5 | 90.8% / 96.4% / 97.4% |
| Discount | 0.5 / 0.9 / 0.99 | 95.8% / 96.4% / 97.0% |
| Exploration multiplier | 0.98 / 0.995 / 0.999 | 98.0% / 96.4% / 78.2% |
| Rewards | default / free steps / −20 walls / +10 goal | 96.4% / 96.8% / 96.4% / 95.0% |

Slow exploration decay kept the agent taking random actions longer. It lowered early success by 18.2 percentage points relative to the default. Smaller updates also delayed learning. Discount and reward changes had smaller effects here. The harsher collision cost matched baseline success, which alone cannot show whether collision counts changed. Returns across different reward scales are not directly comparable.

[Learning rate](exp_learning_rate.png) · [Discount](exp_discount_factor.png) · [Exploration](exp_epsilon_decay.png) · [Rewards](exp_reward_structure.png)

The defaults reached the optimum reliably on this deterministic map. Five seeds and one fixed start provide limited evidence for ranking close settings. A new layout would require retraining, and table size grows with the number of states and actions.
