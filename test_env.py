import unittest
from maze_env import MazeEnv


class MazeTest(unittest.TestCase):
    def test_custom_rewards_and_blocked_moves(self):
        env = MazeEnv(goal_reward=10, wall_penalty=-20, step_penalty=0)
        self.assertEqual(env.reset(), 0)
        for action in (0, 1, 2):
            self.assertEqual(env.step(action), (0, -20, False))
        for action, state in zip([3, 3, 1, 1, 3, 3, 1], [1, 2, 7, 12, 13, 14, 19]):
            self.assertEqual(env.step(action), (state, 0, False))
        self.assertEqual(env.step(1), (24, 10, True))
        self.assertEqual(env.reset(), 0)
