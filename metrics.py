import numpy as np


def mse(y_true_reg, y_pred_reg):
    sum_sqare_diff = 0.0
    n = len(y_true_reg)
    for i in range(n):
        sum_sqare_diff += (y_true_reg[i] - y_pred_reg[i]) ** 2
    return sum_sqare_diff / n


def mae(y_true_reg, y_pred_reg):
    sum_abs_diff = 0.0
    n = len(y_true_reg)
    for i in range(n):
        sum_abs_diff += abs(y_true_reg[i] - y_pred_reg[i])
    return sum_abs_diff / n


def l2(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    return float(np.linalg.norm(x1 - x2))


def l2_sq(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    diff = x1 - x2
    return float(np.sum(diff * diff))


def relu(x):
    x_arr = np.asarray(x, dtype=float)
    out = np.maximum(0.0, x_arr)
    if np.isscalar(x):
        return float(out)
    return out


def huber_loss(y_true, y_pred, delta=1.0):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)

    quad = np.minimum(abs_err, delta)
    lin = abs_err - quad
    loss = 0.5 * quad ** 2 + delta * lin
    return float(np.mean(loss))


def log_cosh_loss(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    x = y_pred - y_true
    return float(np.mean(np.log(np.cosh(x))))


def binary_cross_entropy(y_true, y_pred, eps=1e-7):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, eps, 1.0 - eps)

    loss = - (y_true * np.log(y_pred) +
              (1.0 - y_true) * np.log(1.0 - y_pred))
    return float(np.mean(loss))


def cat_cross_entropy(y_true, y_pred, eps=1e-7):
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, eps, 1.0 - eps)

    y_true = np.asarray(y_true)

    if y_true.ndim == 1:
        idx = y_true.astype(int)
        p_true = y_pred[np.arange(len(idx)), idx]
        loss = -np.log(p_true)
        return float(np.mean(loss))

    #случай one-hot
    y_true = y_true.astype(float)
    loss = -np.sum(y_true * np.log(y_pred), axis=1)
    return float(np.mean(loss))


def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25, eps=1e-7):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, eps, 1.0 - eps)

    pt = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)  # вероятность "правильного" класса
    alpha_t = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)

    loss = -alpha_t * (1.0 - pt) ** gamma * np.log(pt)
    return float(np.mean(loss))


def hinge_loss(y_true, y_pred, scale_pred=False):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    y_pm1 = 2.0 * y_true - 1.0

    if scale_pred:
        y_pred = 2.0 * y_pred - 1.0

    margins = 1.0 - y_pm1 * y_pred
    losses = np.maximum(0.0, margins)
    return float(np.mean(losses))


def dice_loss(y_true, y_pred, eps=1e-7):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    intersection = np.sum(y_true * y_pred)
    denom = np.sum(y_true) + np.sum(y_pred)

    dice = (2.0 * intersection + eps) / (denom + eps)
    return float(1.0 - dice)


def triplet_loss(a, p, n, margin=0.5, squared=False):
    a = np.asarray(a, dtype=float)
    p = np.asarray(p, dtype=float)
    n = np.asarray(n, dtype=float)

    if squared:
        ap = np.sum((a - p) ** 2)
        an = np.sum((a - n) ** 2)
    else:
        ap = np.linalg.norm(a - p)
        an = np.linalg.norm(a - n)

    loss = ap - an + margin
    return float(max(loss, 0.0))


def contrastive_loss(x1, x2, y, margin=1.0):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    y = float(y)

    d = np.linalg.norm(x1 - x2)
    pos_term = y * (d ** 2)
    neg_term = (1.0 - y) * (max(margin - d, 0.0) ** 2)
    return float(pos_term + neg_term)