import numpy as np
import matplotlib.pyplot as plt
from maze_env import MazeEnv


def train(alpha=0.1, gamma=0.95, epsilon_decay=0.995, episodes=1500,
          max_steps=200, seed=0, **reward_kwargs):
    """Train one agent and return per-episode success and steps."""
    np.random.seed(seed)
    env = MazeEnv(**reward_kwargs)
    Q = np.zeros((env.n_states, env.n_actions))
    epsilon, epsilon_min = 1.0, 0.01
    success, steps_log = [], []

    for _ in range(episodes):
        state = env.reset()
        reached = 0
        for step in range(max_steps):
            if np.random.rand() < epsilon:
                action = np.random.randint(env.n_actions)
            else:
                action = np.argmax(Q[state])
            next_state, reward, done = env.step(action)
            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
            state = next_state
            if done:
                reached = 1
                break
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        success.append(reached)
        steps_log.append(step + 1)

    # greedy evaluation: does the trained agent solve it, and in how many steps?
    state = env.reset()
    for i in range(50):
        state, _, done = env.step(np.argmax(Q[state]))
        if done:
            return success, steps_log, i + 1
    return success, steps_log, None   # failed to reach goal


def moving_average(data, window=50):
    return np.convolve(data, np.ones(window) / window, mode="valid")


def run_experiment(name, configs, seeds=(0, 1, 2, 3, 4)):
    """configs: dict of label -> kwargs. Plots curves averaged over seeds."""
    plt.figure(figsize=(8, 5))
    print(f"\n=== {name} ===")
    for label, kwargs in configs.items():
        all_success, final_steps = [], []
        for s in seeds:
            success, _, path_len = train(seed=s, **kwargs)
            all_success.append(success)
            final_steps.append(path_len if path_len else np.nan)
        mean_success = np.mean(all_success, axis=0)
        print(f"First 100 success: {mean_success[:100].mean():.1%}")
        plt.plot(np.arange(50, len(mean_success)+1), moving_average(mean_success), label=label)
        print(f"{label:25s} | greedy path length (avg): {np.nanmean(final_steps):.1f} "
              f"| solved in {np.sum(~np.isnan(final_steps))}/{len(seeds)} runs")
    plt.title(name)
    plt.xlabel("Episode")
    plt.ylabel("Success rate (moving avg, mean of 5 seeds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"exp_{name.replace(' ', '_').lower()}.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    run_experiment("Learning rate", {
        "alpha = 0.01": dict(alpha=0.01),
        "alpha = 0.1":  dict(alpha=0.1),
        "alpha = 0.5":  dict(alpha=0.5),
    })

    run_experiment("Discount factor", {
        "gamma = 0.5":  dict(gamma=0.5),
        "gamma = 0.9":  dict(gamma=0.9),
        "gamma = 0.99": dict(gamma=0.99),
    })

    run_experiment("Epsilon decay", {
        "fast (0.98)":   dict(epsilon_decay=0.98),
        "medium (0.995)": dict(epsilon_decay=0.995),
        "slow (0.999)":  dict(epsilon_decay=0.999),
    })

    run_experiment("Reward structure", {
        "default (+100, -5, -1)":  dict(),
        "no step penalty":         dict(step_penalty=0),
        "harsh walls (-20)":       dict(wall_penalty=-20),
        "tiny goal reward (+10)":  dict(goal_reward=10),
    })