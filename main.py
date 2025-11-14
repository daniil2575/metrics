import numpy as np
from metrics import (
    mse, mae,
    huber_loss, log_cosh_loss,
    binary_cross_entropy, cat_cross_entropy, focal_loss,
    hinge_loss, dice_loss,
    l2, l2_sq, relu,
    triplet_loss, contrastive_loss,
)

def main():
    y_true_reg = [1.0, 2.0, 3.0]
    y_pred_reg = [0.9, 2.1, 2.8]

    print("MSE:", mse(y_true_reg, y_pred_reg))
    print("MAE:", mae(y_true_reg, y_pred_reg))
    print("Huber:", huber_loss(y_true_reg, y_pred_reg, delta=1.0))
    print("log-cosh:", log_cosh_loss(y_true_reg, y_pred_reg))

    y_true_bin = np.array([0, 1, 1, 0], dtype=float)
    y_pred_bin = np.array([0.2, 0.8, 0.6, 0.1], dtype=float)

    print("\nBCE:", binary_cross_entropy(y_true_bin, y_pred_bin))
    print("Focal:", focal_loss(y_true_bin, y_pred_bin, gamma=2.0, alpha=0.25))
    print("Hinge (raw):", hinge_loss(y_true_bin, y_pred_bin, scale_pred=False))
    print("Hinge (scaled):", hinge_loss(y_true_bin, y_pred_bin, scale_pred=True))
    print("Dice:", dice_loss(y_true_bin, y_pred_bin))

    y_true_idx = np.array([0, 2, 1])
    y_pred_cat = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.2, 0.7],
        [0.2, 0.5, 0.3],
    ])
    print("\nCat CE (indices):", cat_cross_entropy(y_true_idx, y_pred_cat))

    y_true_oh = np.eye(3)[y_true_idx] 
    print("Cat CE (one-hot):", cat_cross_entropy(y_true_oh, y_pred_cat))

    v1 = [0.0, 0.0]
    v2 = [1.0, 1.0]
    print("\nL2:", l2(v1, v2))
    print("L2_sq:", l2_sq(v1, v2))
    print("ReLU scalar -1 ->", relu(-1.0))
    print("ReLU vector:", relu([-1.0, 0.0, 2.0]))

    a = [1.0, 0.5]
    p = [1.1, 0.4]
    n = [0.3, 0.1]
    print("\nTriplet (L2):", triplet_loss(a, p, n, margin=0.5, squared=False))
    print("Triplet (L2 squared):", triplet_loss(a, p, n, margin=0.5, squared=True))

    x1 = [0.1, 0.2]
    x2_sim = [0.12, 0.18]
    x2_dis = [0.9, 0.8]
    print("\nContrastive similar:", contrastive_loss(x1, x2_sim, y=1, margin=1.0))
    print("Contrastive dissimilar:", contrastive_loss(x1, x2_dis, y=0, margin=1.0))

if __name__ == "__main__":
    main()