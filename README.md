# Maze Runner

[Open the live demo](https://souparnikavp17.github.io/maze-runner/) · [Technical report and experiments](REPORT.md)

A tabular Q-learning agent learns a shortest path through a 5×5 maze. Select Replay to compare the random and trained policies, Step to advance one attempt, or drag the timeline. The trained agent stops at the goal while the random agent continues.

![Random and trained paths](before_after.png)

## Run locally

Open docs/index.html directly in a modern browser for the saved demo. To reproduce the results on Linux or macOS, run these commands from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest
python train.py
MPLBACKEND=Agg python visualize.py
MPLBACKEND=Agg python experiments.py
python export_demo.py
```

Training overwrites q_table.npy and training_log.npz. Visualization produces before_after.png, learning_curves.png and q_heatmap.png. Experiments produce four exp_*.png plots and print success and greedy path statistics. Omit MPLBACKEND=Agg for interactive Matplotlib windows. The exporter writes docs/data.js using the saved table and log. Keep the episode count divisible by 50 for the chart groups.

## Deployment

GitHub Pages serves the static replay from `docs/` on `main`. Python runs offline. The browser loads HTML, JavaScript, saved trajectories and 50-episode averages. Playback needs no Python server, API or database. The site assumes the supplied grid dimensions, goal, rewards and episode count.

In Settings → Pages, choose Deploy from a branch, select `main` and `/docs`, then save. After retraining, run `python export_demo.py` and commit and push the updated `docs/data.js` to publish the new results.
