import cv2
import numpy as np

data = np.load("../oznitelikler.npz")
X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int32)
X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int32)

y_train_flat = y_train.ravel()
y_test_flat = y_test.ravel()

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2, axis=1))

def manual_knn_predict(X_tr, y_tr, X_te, k):
    preds = []
    for sample in X_te:
        dists = euclidean_distance(X_tr, sample)
        k_indices = np.argsort(dists)[:k]
        k_labels = y_tr[k_indices]
        values, counts = np.unique(k_labels, return_counts=True)
        preds.append(values[np.argmax(counts)])
    return np.array(preds, dtype=np.int32)

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100.0

knn_cv = cv2.ml.KNearest_create()
knn_cv.train(X_train, cv2.ml.ROW_SAMPLE, y_train)

print("=== KNN Karsilastirmasi (Oklid) ===")
for k in [1, 3, 5]:
    manual_preds = manual_knn_predict(X_train, y_train_flat, X_test, k)
    _, cv_preds, _, _ = knn_cv.findNearest(X_test, k=k)
    cv_preds_flat = cv_preds.ravel().astype(np.int32)

    acc_manual = accuracy(y_test_flat, manual_preds)
    acc_cv = accuracy(y_test_flat, cv_preds_flat)
    same_count = np.sum(manual_preds == cv_preds_flat)

    print(f"k={k} | Kendi KNN: %{acc_manual:.2f} | cv2.ml.KNearest: %{acc_cv:.2f} | Birebir Ayni Tahmin: {same_count}/{len(y_test_flat)}")
