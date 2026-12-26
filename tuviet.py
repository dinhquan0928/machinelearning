import numpy as np
from data import X_train, X_test, y_train, y_test


def khoang_cach(a, b):
    """Khoảng cách Euclid giữa 2 điểm."""
    return np.sqrt(np.sum((a - b) ** 2))


def du_doan_1_diem(x_moi, X_train, y_train, k):
    # 1. Tính khoảng cách đến mọi điểm train
    ds = [khoang_cach(x_moi, x) for x in X_train]
    # 2. Lấy vị trí k điểm gần nhất
    gan_nhat = np.argsort(ds)[:k]
    # 3. Bỏ phiếu đa số
    nhan, so_phieu = np.unique(y_train[gan_nhat], return_counts=True)
    return nhan[np.argmax(so_phieu)]


def knn_predict(X_moi, X_train, y_train, k=5):
    return np.array([du_doan_1_diem(x, X_train, y_train, k) for x in X_moi])


if __name__ == "__main__":
    for k in [1, 3, 5, 7, 9]:
        y_pred = knn_predict(X_test, X_train, y_train, k)
        print(f"K={k}: accuracy = {np.mean(y_pred == y_test):.3f}")