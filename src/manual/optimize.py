"""Optimization from scratch.

1) Newton cooling fit  T(t) = Tinf + A*exp(-t/tau)  -- what newton.py does
   with scipy.curve_fit. Nonlinear least squares by Gauss-Newton:
   residual r_i(p) = f(t_i) - y_i, Jacobian rows
       J_i = [1,  e^{-t/tau},  A * e^{-t/tau} * t / tau^2]
   step  delta = solve(J^T J, -J^T r)  (3x3 normal equations)
   with step-halving line search + parameter projection onto the same
   bounds curve_fit was given. This is the 'optimization' course in 30
   lines: normal equations + local convergence control.

2) softmax_regression_gd -- the linear probe written by hand: multiclass
   logistic regression  P = softmax(X W + b)  trained by full-batch
   gradient descent on cross-entropy:
       grad_W = X^T (P - Y) / n + l2*W ,  grad_b = mean(P - Y)
   Same objective train.py's probe optimises on the frozen features,
   minus Adam and augmentations -- a transparent reference point.
"""
import numpy as np


def _model(t, p):
    Tinf, A, tau = p
    return Tinf + A * np.exp(-t / tau)

def newton_cooling_fit(t, y, p0, bounds, max_iter=500, tol=1e-12):
    t, y = np.asarray(t, float), np.asarray(y, float)
    lo, hi = np.array(bounds[0], float), np.array(bounds[1], float)
    p = np.clip(np.array(p0, float), lo, hi)
    ssr = lambda p: float((( _model(t, p) - y) ** 2).sum())
    cur = ssr(p)
    for _ in range(max_iter):
        Tinf, A, tau = p
        e = np.exp(-t / tau)
        J = np.stack([np.ones_like(t), e, A * e * t / tau**2], axis=1)
        r = _model(t, p) - y
        try:
            d = np.linalg.solve(J.T @ J + 1e-10 * np.eye(3), -J.T @ r)
        except np.linalg.LinAlgError:
            break
        step = 1.0                                    # backtracking line search
        for _ in range(60):
            pn = np.clip(p + step * d, lo, hi)
            if ssr(pn) < cur: p, cur, done = pn, ssr(pn), False; break
            step /= 2
        else:
            break                                     # no improving step: converged
        if np.linalg.norm(step * d) < tol: break
    yhat = _model(t, p)
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return p, float(r2)


def softmax_regression_gd(X, y, n_classes, lr=1.0, epochs=2000, l2=1e-4, seed=0):
    """Full-batch GD on softmax CE. Returns W, b and loss trace."""
    X = np.asarray(X, float); n, d = X.shape
    Y = np.eye(n_classes)[y]
    rng = np.random.RandomState(seed)
    W = rng.randn(d, n_classes) * 0.01
    b = np.zeros(n_classes)
    trace = []
    for it in range(epochs):
        Z = X @ W + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        W -= lr * (X.T @ G + l2 * W)
        b -= lr * G.sum(0)
        if it % 100 == 0:
            trace.append(float(-(Y * np.log(P + 1e-12)).sum() / n))
    return W, b, trace


def selfcheck():
    """Replay the Newton series stored in runs/newton.json? Real-data parity
    needs the source frames; instead verify on synthetic data that GD finds
    the true parameters (recovery test), which is the stronger property."""
    rng = np.random.RandomState(0)
    t = np.linspace(0, 7200, 200)
    y = 0.22 + 0.5 * np.exp(-t / 1800) + rng.normal(0, 0.004, t.shape)
    p, r2 = newton_cooling_fit(t, y, p0=[y.min(), y.max() - y.min(), 600],
                               bounds=([0, 0, 1], [1, 2, 1e6]))
    assert abs(p[0] - 0.22) < 0.02 and abs(p[2] - 1800) < 80 and r2 > 0.97, (p, r2)
    # softmax regression recovers a separable problem
    X = np.vstack([rng.randn(80, 10) + 2, rng.randn(80, 10) - 2])
    y = np.array([0] * 80 + [1] * 80)
    W, b, tr = softmax_regression_gd(X, y, 2, lr=0.5, epochs=800)
    acc = ((X @ W + b).argmax(1) == y).mean()
    assert acc > 0.97 and tr[-1] < tr[0], (acc, tr[-1])
    print(f"selfcheck optimize: cooling fit tau={p[2]:.0f}s R2={r2:.3f}, "
          f"logreg GD acc={acc:.3f} (loss {tr[0]:.3f}->{tr[-1]:.3f}) OK")
    return True


if __name__ == "__main__":
    import sys; sys.exit(0 if selfcheck() else 1)
