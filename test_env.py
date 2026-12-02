from maze_env import MazeEnv

env = MazeEnv()
state = env.reset()
print("start state:", state)

# try walking right, right, down, down, right, right, down, down
for action in [3, 3, 3, 1, 3, 3, 1, 1]:
    state, reward, done = env.step(action)
    print("action", action, "-> state", state, "reward", reward, "done", done)