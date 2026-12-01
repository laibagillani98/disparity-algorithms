# Dynamic Programming (scanline optimisation)

Basic dynamic-programming stereo matching, shown step by step in one notebook.

```
1_algo/dynamic_programming/
├── dynamic_programming.ipynb   <- run this (Part A: steps on one scene, Part B: 10 scenes)
└── data/                       <- all figures and CSV files written by the notebook
```

Run from the repository (same environment as before, plus `ipykernel`/Jupyter):

```bash
pip install -r requirements.txt ipykernel
jupyter notebook 1_algo/dynamic_programming/dynamic_programming.ipynb
```

The notebook reuses `data_loader.py`, `evaluation.py`, `pixel_matching.py` and
`block_matching.py` from `1_algo/block_matching/src`, so MAE values are computed on the
same pixels as the earlier experiments.

| Output in `data/` | Content |
|---|---|
| `step0_input.png` … `step6_p2_sweep.png` | Figures of each step on the Adirondack scene |
| `step5_demo_scene_results.csv`, `step6_p2_sweep.csv` | Numbers of steps 5 and 6 |
| `dp_results_10_scenes.csv` | MAE per scene: pixel, block 9x9, DP, SGM raw (reference) |
| `dp_mae_per_scene.png`, `dp_mae_summary.png` | Graphs of the 10-scene comparison |
| `dp_maps_all_scenes.png` | Left image, ground truth, block 9x9 and DP map for every scene |
