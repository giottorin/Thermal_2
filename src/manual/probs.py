"""Probability layer from scratch: softmax, cross-entropy, label smoothing.

Why softmax is written z - max(z): exp() overflows float64 around 709;
shifting by the max keeps the largest term at exp(0)=1 and does not
change the distribution, since exp(z-c)/sum(exp(z-c)) = softmax(z).

Cross-entropy for true label y:  L = -log softmax(z)_y.
Label smoothing eps: the target is not a one-hot but (1-eps) on the true
class and eps/K on every class -- PyTorch implements exactly
  L = -(1-eps)*log p_y - (eps/K) * sum_k log p_k
Used by the pipeline: model(x).softmax(1) (ood/pseudolabel/gradcam) and
nn.CrossEntropyLoss(label_smoothing=0.1) in train.py.

Self-check: parity vs torch.nn.functional on random logits.
"""
import numpy as np


def softmax(z, axis=-1):
    z = np.asarray(z, float)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(z, axis=-1):
    """log softmax without materialising probabilities:
    log p_k = z_k - max - log sum exp(z - max)."""
    z = np.asarray(z, float)
    m = z.max(axis=axis, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=axis, keepdims=True))


def cross_entropy(logits, y):
    """Mean -log p_true over the batch (numpy version)."""
    lp = log_softmax(logits)
    return float(-lp[np.arange(len(y)), y].mean())


def label_smooth_ce(logits, y, eps):
    """PyTorch convention: -(1-eps)*logp_true - (eps/K)*sum_k logp_k."""
    lp = log_softmax(logits)
    K = logits.shape[1]
    nll = -lp[np.arange(len(y)), y]
    smooth = -lp.mean(axis=1)
    return float(((1 - eps) * nll + eps * smooth).mean())


def selfcheck():
    import torch
    import torch.nn.functional as F
    rng = np.random.RandomState(0)
    z = rng.randn(64, 17) * 5                      # big logits: tests stability
    y = rng.randint(0, 17, 64)
    t = torch.tensor(z)
    assert np.allclose(softmax(z), torch.softmax(t, 1).numpy(), atol=1e-12)
    assert abs(cross_entropy(z, y) -
               F.cross_entropy(t, torch.tensor(y)).item()) < 1e-10
    for eps in (0.1, 0.2):
        ref = F.cross_entropy(t, torch.tensor(y), label_smoothing=eps).item()
        assert abs(label_smooth_ce(z, y, eps) - ref) < 1e-10, (eps, ref)
    # overflow guard: z=1000 would inf/inf = nan without the max-shift
    assert np.isfinite(softmax(np.array([[1000., 0, 0]]))).all()
    print("selfcheck probs: torch parity (softmax, CE, label_smoothing 0.1/0.2) OK")
    return True


if __name__ == "__main__":
    import sys; sys.exit(0 if selfcheck() else 1)
