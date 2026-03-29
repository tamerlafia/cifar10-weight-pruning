def structural_prune(clf, ratio=0.40):
    c2 = copy.deepcopy(clf)

    for li in range(len(c2.coefs_) - 1):
        W_in  = c2.coefs_[li]
        b_in  = c2.intercepts_[li]
        W_out = c2.coefs_[li + 1]

        scores = np.sum(np.abs(W_in), axis=0) + np.abs(b_in)
        keep   = scores > np.percentile(scores, ratio * 100)

        c2.coefs_[li]      = W_in[:, keep]
        c2.intercepts_[li] = b_in[keep]
        c2.coefs_[li + 1]  = W_out[keep, :]

    c2.hidden_layer_sizes = tuple(w.shape[1] for w in c2.coefs_[:-1])
    return c2

print('Applying structural pruning (40% neurons removed per layer) ...')

clf_pruned = structural_prune(clf, ratio=PRUNE_RATIO)

pruned_acc = float(accuracy_score(y_te, clf_pruned.predict(X_te)))
print(f'Pruned test accuracy: {pruned_acc:.4f}')

t0 = time.perf_counter()
for _ in range(N_SPEED):
    clf_pruned.predict(X_te[:1])
pruned_speed_ms = (time.perf_counter() - t0) / N_SPEED * 1000
print(f'Pruned inference speed: {pruned_speed_ms:.4f} ms/sample')

baseline_params = sum(w.size for w in clf.coefs_)        + sum(b.size for b in clf.intercepts_)
pruned_params   = sum(w.size for w in clf_pruned.coefs_) + sum(b.size for b in clf_pruned.intercepts_)
speedup         = baseline_speed_ms / pruned_speed_ms

lr_info = []
for li in range(len(clf.hidden_layer_sizes)):
    base_n   = clf.hidden_layer_sizes[li]
    pruned_n = clf_pruned.hidden_layer_sizes[li]
    lr_info.append({'layer': li+1, 'base': base_n, 'pruned': pruned_n, 'removed': base_n - pruned_n})

print('\n' + '─' * 55)
print(f'  Baseline  : {baseline_acc*100:.2f}%  |  {baseline_speed_ms:.3f} ms  |  {baseline_params:,} params')
print(f'  Pruned    : {pruned_acc*100:.2f}%  |  {pruned_speed_ms:.3f} ms  |  {pruned_params:,} params')
print(f'  Delta     : {(pruned_acc - baseline_acc)*100:+.2f}%  |  {speedup:.2f}x faster  |  {baseline_params - pruned_params:,} fewer params')
print('─' * 55)
print('\nNeurons per layer:')
for info in lr_info:
    print(f"  Layer {info['layer']}: {info['base']} → {info['pruned']}  ({info['removed']} removed)")

