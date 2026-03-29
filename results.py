results = {
    'dataset':        'CIFAR-10 (real, 32x32x3 = 3072 features, 10 classes)',
    'architecture':   f'3072 -> {HIDDEN[0]} -> {HIDDEN[1]} -> 10',
    'epochs':         EPOCHS,
    'input_features': N_FEATURES,
    'train_accs':     [round(v, 4) for v in train_accs],
    'val_accs':       [round(v, 4) for v in val_accs],
    'baseline': {
        'accuracy': round(baseline_acc * 100, 2),
        'speed_ms': round(baseline_speed_ms, 3),
        'params':   baseline_params,
        'arch':     [N_FEATURES] + list(HIDDEN) + [10],
    },
    'pruned': {
        'accuracy': round(pruned_acc * 100, 2),
        'speed_ms': round(pruned_speed_ms, 3),
        'params':   pruned_params,
        'arch':     [N_FEATURES] + list(clf_pruned.hidden_layer_sizes) + [10],
    },
    'delta': {
        'accuracy':           round((pruned_acc - baseline_acc) * 100, 2),
        'speedup':            round(speedup, 2),
        'params_removed':     baseline_params - pruned_params,
        'params_pct_removed': round((1 - pruned_params / baseline_params) * 100, 1),
    },
    'layer_summaries': layer_summaries,
    'layer_removals':  lr_info,
    'rep_weights':     {str(k): v for k, v in rep_weights.items()},
    'prune_ratio':     PRUNE_RATIO,
}

with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)

print('Saved results.json')
print('Saved weight_changes.csv')
print('\nPaste results.json back to Claude to update the HTML dashboard.')

