
import numpy as np
from data import X_train, X_test, y_train, y_test
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Tạo dữ liệu: quãng đường (km), khối lượng (kg)
rng = np.random.default_rng(42)
km = rng.uniform(1, 50, 200)
kg = rng.uniform(0.5, 30, 200)
X = np.column_stack([km, kg])
y = (km + 0.8 * kg + rng.normal(0, 6, 200) > 38).astype(int)  # 1 = trễ

# 2. Chia train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Chuẩn hóa (chỉ fit trên tập train)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 4. Huấn luyện và đánh giá với vài giá trị K
for k in [1, 3, 5, 7, 9]:
    model = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
    print(f"K={k}: accuracy = {accuracy_score(y_test, model.predict(X_test_s)):.3f}")

# 5. Mô hình minh họa K = 5
model = KNeighborsClassifier(n_neighbors=5).fit(X_train_s, y_train)
print("Confusion matrix:\n", confusion_matrix(y_test, model.predict(X_test_s)))

# 6. Dự đoán đơn mới: 30 km, 12 kg
don_moi = scaler.transform([[30, 12]])
print("Đơn mới:", "Trễ" if model.predict(don_moi)[0] == 1 else "Đúng hạn")
print("Xác suất [đúng hạn, trễ]:", model.predict_proba(don_moi)[0])