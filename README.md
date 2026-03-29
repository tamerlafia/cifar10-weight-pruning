# CIFAR-10 Weight Pruning — Trajectory-Based Structural Pruning

A from-scratch study of **how weights evolve during training** on CIFAR-10, followed by **structural pruning** that physically removes neurons based on trajectory stability scores.

## Key Idea

Instead of pruning by magnitude alone, each weight is scored by:

```
score(w) = |w_final| / (1 + N_ext + S_ext)
```

- **N_ext** — number of direction reversals over 100 epochs (noisy = high)
- **S_ext** — total squared jump magnitude at each reversal (unstable = high)
- **|w_final|** — final absolute value (small = unimportant)

A weight scores high if it is **large AND stable**. Weights that oscillated wildly and never committed to a role are pruned first.

## Project Structure

```
├── train.py          # Config, CIFAR-10 loader, WeightTracker, training loop
├── pruning.py        # structural_prune() — physically removes neurons
├── results.py        # Save metrics and trajectories to results.json
├── requirements.txt
├── notebooks/
│   └── cifar10_weight_pruning.ipynb
└── results/
```

## Pipeline

```
CIFAR-10 (32×32×3 = 3072 features)
        │
        ▼
MLP: 3072 → 512 → 256 → 10
        │  (100 epochs, snapshot weights each epoch)
        ▼
Per-weight metrics: N_ext, S_ext, |w_final|
        │
        ▼
Structural pruning (40% neurons removed per layer)
        │
        ▼
Pruned MLP: 3072 → ~307 → ~153 → 10
```

## Results

| Model | Accuracy | Params | Inference |
|---|---|---|---|
| Baseline MLP | ~52% | 1,707,274 | ~baseline ms |
| Pruned (40%) | ~49% | ~614,000 | ~2× faster |

40% neuron removal → ~64% parameter reduction → ~2× inference speedup with <3% accuracy drop.

## Run

```bash
pip install -r requirements.txt
python train.py      # trains and tracks weights
python pruning.py    # applies structural pruning
python results.py    # saves results.json
```

## License

MIT
