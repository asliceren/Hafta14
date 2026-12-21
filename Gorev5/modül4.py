import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern, hog
from sklearn.metrics import confusion_matrix, accuracy_score

DATASET_DIR = "../hazir_veri_seti"
CLASSES = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
IMG_SIZE = (128, 128)

def extract_color_histogram(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])
    hist = np.concatenate([hist_h, hist_s, hist_v]).flatten()
    return (hist / (np.linalg.norm(hist) + 1e-7)).astype(np.float32)

def extract_lbp(gray):
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype(np.float32)
    return (hist / (np.linalg.norm(hist) + 1e-7)).astype(np.float32)

def extract_hog(gray):
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True
    )
    return (features / (np.linalg.norm(features) + 1e-7)).astype(np.float32)

def load_features(split_name):
    color_list, lbp_list, hog_list, labels, paths = [], [], [], [], []
    split_path = os.path.join(DATASET_DIR, split_name)
    for label_idx, cls_name in enumerate(CLASSES):
        cls_path = os.path.join(split_path, cls_name)
        if not os.path.isdir(cls_path):
            continue
        for file_name in sorted(os.listdir(cls_path)):
            if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(cls_path, file_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_resized = cv2.resize(img, IMG_SIZE)
            gray_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
            color_list.append(extract_color_histogram(img_resized))
            lbp_list.append(extract_lbp(gray_resized))
            hog_list.append(extract_hog(gray_resized))
            labels.append(label_idx)
            paths.append(img_path)
    X_color = np.array(color_list, dtype=np.float32)
    X_lbp = np.array(lbp_list, dtype=np.float32)
    X_hog = np.array(hog_list, dtype=np.float32)
    X_all = np.hstack([X_color, X_lbp, X_hog]).astype(np.float32)
    y = np.array(labels, dtype=np.int32).reshape(-1, 1)
    return X_color, X_lbp, X_hog, X_all, y, paths

def train_and_predict(model_name, X_tr, y_tr, X_te):
    if model_name.startswith("KNN"):
        k = int(model_name.split("=")[1].replace(")", ""))
        model = cv2.ml.KNearest_create()
        model.train(X_tr, cv2.ml.ROW_SAMPLE, y_tr)
        _, preds, _, _ = model.findNearest(X_te, k=k)
        return preds.ravel().astype(np.int32)
    if model_name == "SVM_Linear":
        model = cv2.ml.SVM_create()
        model.setType(cv2.ml.SVM_C_SVC)
        model.setKernel(cv2.ml.SVM_LINEAR)
        model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
        model.trainAuto(X_tr, cv2.ml.ROW_SAMPLE, y_tr)
        _, preds = model.predict(X_te)
        return preds.ravel().astype(np.int32)
    if model_name == "SVM_RBF":
        model = cv2.ml.SVM_create()
        model.setType(cv2.ml.SVM_C_SVC)
        model.setKernel(cv2.ml.SVM_RBF)
        model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
        model.trainAuto(X_tr, cv2.ml.ROW_SAMPLE, y_tr)
        _, preds = model.predict(X_te)
        return preds.ravel().astype(np.int32)
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(10)
    model.setMinSampleCount(2)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01))
    model.train(X_tr, cv2.ml.ROW_SAMPLE, y_tr)
    _, preds = model.predict(X_te)
    return preds.ravel().astype(np.int32)

Xc_tr, Xl_tr, Xh_tr, Xa_tr, y_tr, _ = load_features("train")
Xc_te, Xl_te, Xh_te, Xa_te, y_te, te_paths = load_features("test")
y_te_flat = y_te.ravel()

model_names = ["KNN (k=1)", "KNN (k=3)", "KNN (k=5)", "SVM_Linear", "SVM_RBF", "RTrees"]
best_name = None
best_acc = -1.0
best_preds = None

print("=== 1. TUM MODELLERIN DOGURLUK VE KARISIKLIK MATRISI ===")
for m_name in model_names:
    preds = train_and_predict(m_name, Xa_tr, y_tr, Xa_te)
    acc = accuracy_score(y_te_flat, preds) * 100.0
    cm = confusion_matrix(y_te_flat, preds)
    print(f"\nModel: {m_name} | Dogruluk: %{acc:.2f}")
    print(cm)
    if acc > best_acc:
        best_acc = acc
        best_name = m_name
        best_preds = preds

print(f"\n=== 2. EN IYI MODEL ({best_name}) OZNITELIK KARSILASTIRMA TABLOSU ===")
feature_sets = [
    ("Yalniz Renk", Xc_tr, Xc_te),
    ("Yalniz LBP", Xl_tr, Xl_te),
    ("Yalniz HoG", Xh_tr, Xh_te),
    ("Hepsi Birlikte", Xa_tr, Xa_te)
]
print(f"{'Oznitelik Grubu':<18} | {'Boyut':<6} | {'Dogruluk (%)':<12}")
print("-" * 42)
for f_name, f_tr, f_te in feature_sets:
    preds_f = train_and_predict(best_name, f_tr, y_tr, f_te)
    acc_f = accuracy_score(y_te_flat, preds_f) * 100.0
    print(f"{f_name:<18} | {f_tr.shape[1]:<6} | %{acc_f:.2f}")

wrong_indices = np.where(best_preds != y_te_flat)[0]
print(f"\n=== 3. YANLIS SINIFLANDIRILAN ILK 5 RESIM ({len(wrong_indices)} hata bulundu) ===")
show_count = min(5, len(wrong_indices))

if show_count > 0:
    plt.figure(figsize=(15, 4))
    for i in range(show_count):
        idx = wrong_indices[i]
        true_cls = CLASSES[y_te_flat[idx]]
        pred_cls = CLASSES[best_preds[idx]]
        img_bgr = cv2.imread(te_paths[idx])
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        print(f"{i+1}. {os.path.basename(te_paths[idx])} | Gercek: {true_cls} -> Tahmin: {pred_cls}")
        plt.subplot(1, show_count, i + 1)
        plt.imshow(img_rgb)
        plt.title(f"G: {true_cls}\nT: {pred_cls}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("yanlis_siniflandirilan_5_resim.png")
    plt.show()
else:
    print("Test kumesinde yanlis siniflandirilan resim yok.")
