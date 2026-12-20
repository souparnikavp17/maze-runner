import numpy as np
from maze_env import MazeEnv

np.random.seed(0)
env = MazeEnv()

# hyperparameters (starting values, you'll tune these later)
alpha = 0.1            # learning rate
gamma = 0.95           # discount factor
epsilon = 1.0          # start fully exploring
epsilon_min = 0.01
epsilon_decay = 0.995
episodes = 2000
max_steps = 200        # stop an episode if the agent wanders too long

# the Q-table: one row per state, one column per action
Q = np.zeros((env.n_states, env.n_actions))

# things we will log for the graphs later
rewards_per_episode = []
steps_per_episode = []
success_per_episode = []

for episode in range(episodes):
    state = env.reset()
    total_reward = 0
    reached_goal = False

    for step in range(max_steps):
        # epsilon-greedy: explore randomly or use the best known action
        if np.random.rand() < epsilon:
            action = np.random.randint(env.n_actions)
        else:
            action = np.argmax(Q[state])

        next_state, reward, done = env.step(action)

        # the Q-learning update
        best_next = np.max(Q[next_state])
        Q[state, action] += alpha * (reward + gamma * best_next - Q[state, action])

        state = next_state
        total_reward += reward

        if done:
            reached_goal = True
            break

    # make the agent explore a little less after each episode
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    rewards_per_episode.append(total_reward)
    steps_per_episode.append(step + 1)
    success_per_episode.append(1 if reached_goal else 0)

    if (episode + 1) % 200 == 0:
        recent = np.mean(success_per_episode[-200:])
        print(f"Episode {episode + 1}: success rate (last 200) = {recent:.2f}, epsilon = {epsilon:.3f}")

np.save("q_table.npy", Q)
print("Training done. Q-table saved.")

np.savez("training_log.npz",
         rewards=rewards_per_episode,
         steps=steps_per_episode,
         success=success_per_episode)

# test: always pick the best action (epsilon = 0)
state = env.reset()
path = [env.pos]
for _ in range(50):
    action = np.argmax(Q[state])
    state, reward, done = env.step(action)
    path.append(env.pos)
    if done:
        break

print("Path taken:", path)