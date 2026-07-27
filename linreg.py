import numpy as np
from sklearn.linear_model import LinearRegression


def predict(X, w, b):
    return X @ w + b


def mse(y, y_hat):
    return np.mean((y_hat - y) ** 2)


def grads(X, y, w, b):
    r = predict(X, w, b) - y
    return 2 * X.T @ r / len(y), 2 * r.mean()


def fit(X, y, lr=0.1, n_iters=1000):
    n_features = X.shape[1]
    w = np.zeros(n_features)
    b = 0.0
    for _ in range(n_iters):
        dw, db = grads(X, y, w, b)
        w -= lr * dw
        b -= lr * db
    return w, b


def numerical_grad_check(X, y, w, b, eps=1e-6):
    dw, db = grads(X, y, w, b)

    dw_num = np.zeros_like(w)
    for i in range(len(w)):
        w_plus, w_minus = w.copy(), w.copy()
        w_plus[i] += eps
        w_minus[i] -= eps
        dw_num[i] = (mse(y, predict(X, w_plus, b)) - mse(y, predict(X, w_minus, b))) / (2 * eps)

    db_num = (mse(y, predict(X, w, b + eps)) - mse(y, predict(X, w, b - eps))) / (2 * eps)

    return np.allclose(dw, dw_num, atol=1e-4) and np.allclose(db, db_num, atol=1e-4)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n_samples, n_features = 200, 3
    X = rng.normal(size=(n_samples, n_features))
    true_w = np.array([2.0, -3.0, 1.5])
    true_b = 4.0
    y = X @ true_w + true_b + rng.normal(scale=0.1, size=n_samples)

    w, b = fit(X, y, lr=0.1, n_iters=2000)
    print("learned w:", w, "learned b:", b)
    print("train mse:", mse(y, predict(X, w, b)))

    ok = numerical_grad_check(X, y, w, b)
    print("gradient check passed:", ok)
    assert ok, "gradient check failed"

    sk = LinearRegression().fit(X, y)
    print("sklearn w:", sk.coef_, "sklearn b:", sk.intercept_)

    assert np.allclose(w, sk.coef_, atol=1e-2)
    assert np.allclose(b, sk.intercept_, atol=1e-2)
    print("matches sklearn")
