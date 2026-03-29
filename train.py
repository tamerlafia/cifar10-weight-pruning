import copy, json, time, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

N_CLASSES    = 10
N_FEATURES   = 3072
EPOCHS       = 100
HIDDEN       = (512, 256)
PRUNE_RATIO  = 0.40
SAMPLE_TRAJ  = 2000
RANDOM_STATE = 42
BATCH_SIZE   = 256
LR           = 1e-3
N_SPEED      = 500

CIFAR_LABELS = ['airplane','automobile','bird','cat','deer',
                'dog','frog','horse','ship','truck']

def load_cifar10_torch():
    import torch, torchvision
    import torchvision.transforms as transforms
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = torchvision.datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform)
    test_ds  = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    def ds_to_numpy(ds):
        X = np.array([np.array(img).flatten() for img, _ in ds], dtype=np.float32)
        y = np.array([label for _, label in ds], dtype=np.int32)
        return X, y
    print('Converting to numpy ...')
    return (*ds_to_numpy(train_ds), *ds_to_numpy(test_ds))

def load_cifar10_keras():
    import tensorflow as tf
    (X_tr, y_tr), (X_te, y_te) = tf.keras.datasets.cifar10.load_data()
    X_tr = X_tr.reshape(len(X_tr), -1).astype(np.float32) / 255.0
    X_te = X_te.reshape(len(X_te), -1).astype(np.float32) / 255.0
    return X_tr, y_tr.flatten().astype(np.int32), X_te, y_te.flatten().astype(np.int32)

def load_cifar10_raw(data_dir='./cifar-10-batches-py'):
    import pickle
    def load_batch(f):
        with open(f, 'rb') as fo:
            d = pickle.load(fo, encoding='bytes')
        return d[b'data'].astype(np.float32) / 255.0, np.array(d[b'labels'], dtype=np.int32)
    Xs, ys = zip(*[load_batch(os.path.join(data_dir, f'data_batch_{i}')) for i in range(1, 6)])
    X_te, y_te = load_batch(os.path.join(data_dir, 'test_batch'))
    return np.vstack(Xs), np.concatenate(ys), X_te, y_te

def load_cifar10():
    for name, loader in [
        ('PyTorch / torchvision', load_cifar10_torch),
        ('TensorFlow / Keras',    load_cifar10_keras),
        ('Raw binary files',      load_cifar10_raw),
    ]:
        try:
            print(f'Trying {name} ...')
            data = loader()
            print(f'  Loaded via {name}')
            return data
        except Exception as e:
            print(f'  Failed: {e}')
    raise RuntimeError('Could not load CIFAR-10')

X_tr_raw, y_tr, X_te_raw, y_te = load_cifar10()
print(f'Train shape: {X_tr_raw.shape}  |  Test shape: {X_te_raw.shape}')

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr_raw)
X_te = scaler.transform(X_te_raw)
print('Normalisation applied (mean=0, std=1 per feature)')

class WeightTracker:
    def __init__(self, n_weights, sample_size=2000, seed=42):
        self.n     = n_weights
        self.prev  = None
        self.prev2 = None
        self.n_ext = np.zeros(n_weights, dtype=np.int32)
        self.s_ext = np.zeros(n_weights, dtype=np.float64)
        rng = np.random.default_rng(seed)
        self.sample_idx = rng.choice(n_weights, min(sample_size, n_weights), replace=False)
        self.traj = []

    def update(self, flat: np.ndarray):
        self.traj.append(flat[self.sample_idx].copy())
        if self.prev is None:
            self.prev = flat.copy()
            return
        if self.prev2 is None:
            self.prev2 = self.prev
            self.prev  = flat.copy()
            return
        d1  = self.prev  - self.prev2
        d2  = flat       - self.prev
        ext = (d1 * d2) < 0
        self.n_ext += ext.astype(np.int32)
        self.s_ext += (np.maximum(np.abs(d1), np.abs(d2)) ** 2) * ext
        self.prev2  = self.prev
        self.prev   = flat.copy()

    def finalize(self):
        finals   = self.prev if self.prev is not None else np.zeros(self.n)
        imps     = np.abs(finals) / (1 + self.n_ext + self.s_ext + 1e-12)
        traj_arr = np.array(self.traj).T
        return finals, self.n_ext, self.s_ext, imps, traj_arr

clf = MLPClassifier(
    hidden_layer_sizes=HIDDEN,
    activation='relu',
    solver='adam',
    learning_rate_init=LR,
    max_iter=1,
    warm_start=True,
    random_state=RANDOM_STATE,
    batch_size=BATCH_SIZE
)

trackers   = {}
train_accs = []
val_accs   = []

print(f'Training MLP: 3072 → {HIDDEN[0]} → {HIDDEN[1]} → 10  |  {EPOCHS} epochs')

for epoch in range(EPOCHS):
    clf.fit(X_tr, y_tr)
    train_accs.append(float(accuracy_score(y_tr, clf.predict(X_tr))))
    val_accs.append(float(accuracy_score(y_te, clf.predict(X_te))))

    for li, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        flat = np.concatenate([W.ravel(), b.ravel()])
        if li not in trackers:
            trackers[li] = WeightTracker(len(flat), SAMPLE_TRAJ, seed=RANDOM_STATE + li)
        trackers[li].update(flat)

    if (epoch + 1) % 10 == 0:
        print(f'  Epoch {epoch+1:3d}/{EPOCHS}  train={train_accs[-1]:.4f}  val={val_accs[-1]:.4f}')

baseline_acc = float(accuracy_score(y_te, clf.predict(X_te)))
print(f'\nBaseline test accuracy: {baseline_acc:.4f}')

t0 = time.perf_counter()
for _ in range(N_SPEED):
    clf.predict(X_te[:1])
baseline_speed_ms = (time.perf_counter() - t0) / N_SPEED * 1000
print(f'Baseline inference speed: {baseline_speed_ms:.4f} ms/sample')

print('Finalizing weight metrics ...')
rows           = []
layer_summaries = []
rep_weights    = {}

for li, tracker in trackers.items():
    finals, n_exts, s_exts, imps, traj_arr = tracker.finalize()
    sample_idx = tracker.sample_idx

    layer_summaries.append({
        'layer':          li,
        'n_weights':      int(len(finals)),
        'avg_N_ext':      float(np.mean(n_exts)),
        'avg_S_ext':      float(np.mean(s_exts)),
        'avg_abs_final':  float(np.mean(np.abs(finals))),
        'avg_importance': float(np.mean(imps)),
    })

    for w_idx in range(len(finals)):
        rows.append({
            'layer':            li,
            'weight_index':     w_idx,
            'N_ext':            int(n_exts[w_idx]),
            'S_ext':            round(float(s_exts[w_idx]), 8),
            'final_value':      round(float(finals[w_idx]), 6),
            'importance_score': round(float(imps[w_idx]),   8),
        })

    s_imps  = imps[sample_idx]
    s_nexts = n_exts[sample_idx]
    top_imp   = np.argsort(s_imps)[-3:][::-1]
    top_noisy = np.argsort(s_nexts)[-2:][::-1]
    wt = {}
    for si in top_imp:
        wt[f'w{sample_idx[si]} important'] = [round(float(v), 5) for v in traj_arr[si]]
    for si in top_noisy:
        wt[f'w{sample_idx[si]} noisy']     = [round(float(v), 5) for v in traj_arr[si]]
    rep_weights[li] = wt

df = pd.DataFrame(rows)
df.to_csv('weight_changes.csv', index=False)
print(f'Saved weight_changes.csv  —  {len(df):,} rows')
print('\nLayer summary:')
print(pd.DataFrame(layer_summaries).to_string(index=False))

