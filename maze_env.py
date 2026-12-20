import numpy as np

class MazeEnv:
    # actions: 0 = up, 1 = down, 2 = left, 3 = right
    MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, goal_reward=100, wall_penalty=-5, step_penalty=-1):
        # 0 = free cell, 1 = wall
        self.grid = np.array([
            [0, 0, 0, 1, 0],
            [1, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 1, 0],
        ])
        self.goal_reward = goal_reward
        self.wall_penalty = wall_penalty
        self.step_penalty = step_penalty
        self.start = (0, 0)
        self.goal = (4, 4)
        self.n_rows, self.n_cols = self.grid.shape
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = 4
        self.pos = self.start

    def reset(self):
        self.pos = self.start
        return self._to_state(self.pos)

    def step(self, action):
        dr, dc = self.MOVES[action]
        r, c = self.pos[0] + dr, self.pos[1] + dc

        # hit the boundary or a wall: stay in place, small penalty
        if r < 0 or r >= self.n_rows or c < 0 or c >= self.n_cols or self.grid[r, c] == 1:
            return self._to_state(self.pos), self.wall_penalty, False

        self.pos = (r, c)

        if self.pos == self.goal:
            return self._to_state(self.pos), self.goal_reward, True

        return self._to_state(self.pos), self.step_penalty, False

    def _to_state(self, pos):
        return pos[0] * self.n_cols + pos[1]