import time
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from data import X_train, X_test, y_train, y_test
from tuviet import knn_predict

print(" K | Tự viết | Sklearn | Giống nhau | ms tự viết | ms sklearn")
for k in [1, 3, 5, 7, 9]:
    t = time.perf_counter()
    y1 = knn_predict(X_test, X_train, y_train, k)
    t1 = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    y2 = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).predict(X_test)
    t2 = (time.perf_counter() - t) * 1000

    print(f"{k:2} | {np.mean(y1 == y_test):7.3f} | {np.mean(y2 == y_test):7.3f} | "
          f"{np.sum(y1 == y2):5}/{len(y_test)}   | {t1:10.1f} | {t2:10.1f}")