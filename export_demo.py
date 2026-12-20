"""Export the same random and greedy rollouts used by visualize.py."""
import json
from pathlib import Path

import numpy as np
from maze_env import MazeEnv

env = MazeEnv()
q = np.load("q_table.npy")
rng = np.random.RandomState(0)


def replay(trained):
    state = env.reset()
    frames = [[state, 0]]
    for _ in range(50):
        action = q[state].argmax() if trained else rng.randint(env.n_actions)
        state, reward, done = env.step(action)
        frames.append([state, frames[-1][1] + reward])
        if done:
            break
    return frames


with np.load("training_log.npz") as log:
    curves = {key: values.reshape(-1, 50).mean(axis=1).round(2).tolist()
              for key, values in log.items()}
data = dict(grid=env.grid.flatten().tolist(), goal=env._to_state(env.goal),
            before=replay(False), after=replay(True), curves=curves)
Path("site/dist/data.js").write_text("const run = " + json.dumps(data) + ";\n")
print(data["before"][-1], data["after"][-1])
