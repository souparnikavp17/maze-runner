import numpy as np
import matplotlib.pyplot as plt
from maze_env import MazeEnv

np.random.seed(0)
env = MazeEnv()
Q = np.load("q_table.npy")
log = np.load("training_log.npz")


def moving_average(data, window=50):
    return np.convolve(data, np.ones(window) / window, mode="valid")


def run_episode(policy, max_steps=50):
    """Run one episode and return the list of positions visited."""
    state = env.reset()
    path = [env.pos]
    for _ in range(max_steps):
        action = policy(state)
        state, reward, done = env.step(action)
        path.append(env.pos)
        if done:
            break
    return path


def draw_maze(ax, path, title):
    ax.imshow(env.grid, cmap="Greys")  # walls are dark
    ax.scatter(env.start[1], env.start[0], c="green", s=300, marker="s", label="Start")
    ax.scatter(env.goal[1], env.goal[0], c="gold", s=400, marker="*", label="Goal")
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    ax.plot(cols, rows, "r-o", markersize=4, linewidth=2, label="Agent path")
    ax.set_title(title)
    ax.set_xticks(range(env.n_cols))
    ax.set_yticks(range(env.n_rows))
    ax.legend(loc="upper right", fontsize=7)


# --- 1. Before vs after training ---
random_policy = lambda s: np.random.randint(env.n_actions)
trained_policy = lambda s: np.argmax(Q[s])

before_path = run_episode(random_policy)
after_path = run_episode(trained_policy)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
draw_maze(axes[0], before_path, f"Before training ({len(before_path) - 1} steps)")
draw_maze(axes[1], after_path, f"After training ({len(after_path) - 1} steps)")
plt.tight_layout()
plt.savefig("before_after.png", dpi=150)
plt.show()

# --- 2. Learning curves ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(np.arange(50, len(log["steps"])+1), moving_average(log["rewards"]))
axes[0].set_title("Reward per episode (moving avg)")
axes[0].set_xlabel("Episode")

axes[1].plot(np.arange(50, len(log["steps"])+1), moving_average(log["steps"]))
axes[1].set_title("Steps per episode (moving avg)")
axes[1].set_xlabel("Episode")

axes[2].plot(np.arange(50, len(log["steps"])+1), moving_average(log["success"]))
axes[2].set_title("Success rate (moving avg)")
axes[2].set_xlabel("Episode")

plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
plt.show()

# --- 3. Q-value heatmap (bonus) ---
best_q = Q.max(axis=1).reshape(env.n_rows, env.n_cols)
best_q = np.where(env.grid == 1, np.nan, best_q)  # hide walls

plt.figure(figsize=(5, 5))
plt.imshow(best_q, cmap="viridis")
plt.colorbar(label="max Q-value")
plt.title("Learned value of each cell")
plt.savefig("q_heatmap.png", dpi=150)
plt.show()