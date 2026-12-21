import os
import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog

DATASET_DIR = "../hazir_veri_seti"
CLASSES = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
IMG_SIZE = (128, 128)

def extract_color_histogram(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])
    hist = np.concatenate([hist_h, hist_s, hist_v]).flatten()
    hist = hist / (np.linalg.norm(hist) + 1e-7)
    return hist

def extract_lbp(gray):
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype(np.float32)
    hist = hist / (np.linalg.norm(hist) + 1e-7)
    return hist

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
    features = features / (np.linalg.norm(features) + 1e-7)
    return features

def build_dataset(split_name):
    features_list = []
    labels_list = []
    split_path = os.path.join(DATASET_DIR, split_name)

    for label_idx, cls_name in enumerate(CLASSES):
        cls_path = os.path.join(split_path, cls_name)
        if not os.path.isdir(cls_path):
            continue

        for file_name in os.listdir(cls_path):
            if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            img_path = os.path.join(cls_path, file_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img_resized = cv2.resize(img, IMG_SIZE)
            gray_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

            color_feat = extract_color_histogram(img_resized)
            lbp_feat = extract_lbp(gray_resized)
            hog_feat = extract_hog(gray_resized)

            combined = np.concatenate([color_feat, lbp_feat, hog_feat])
            features_list.append(combined)
            labels_list.append(label_idx)

    X = np.array(features_list, dtype=np.float32)
    y = np.array(labels_list, dtype=np.int32).reshape(-1, 1)
    return X, y

X_train, y_train = build_dataset("train")
X_test, y_test = build_dataset("test")

np.savez("../oznitelikler.npz", X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)

print("X_train shape:", X_train.shape, "dtype:", X_train.dtype)
print("y_train shape:", y_train.shape, "dtype:", y_train.dtype)
print("X_test shape:", X_test.shape, "dtype:", X_test.dtype)
print("y_test shape:", y_test.shape, "dtype:", y_test.dtype)
