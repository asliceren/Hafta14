import cv2
import numpy as np

data = np.load("../oznitelikler.npz")
X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int32)
X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int32)

y_test_flat = y_test.ravel()

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred) * 100.0

svm_linear = cv2.ml.SVM_create()
svm_linear.setType(cv2.ml.SVM_C_SVC)
svm_linear.setKernel(cv2.ml.SVM_LINEAR)
svm_linear.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
svm_linear.trainAuto(X_train, cv2.ml.ROW_SAMPLE, y_train)
svm_linear.save("svm_linear_model.xml")

svm_rbf = cv2.ml.SVM_create()
svm_rbf.setType(cv2.ml.SVM_C_SVC)
svm_rbf.setKernel(cv2.ml.SVM_RBF)
svm_rbf.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
svm_rbf.trainAuto(X_train, cv2.ml.ROW_SAMPLE, y_train)
svm_rbf.save("svm_rbf_model.xml")

rtrees = cv2.ml.RTrees_create()
rtrees.setMaxDepth(10)
rtrees.setMinSampleCount(2)
rtrees.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 0.01))
rtrees.train(X_train, cv2.ml.ROW_SAMPLE, y_train)
rtrees.save("rtrees_model.xml")

loaded_svm_linear = cv2.ml.SVM_load("svm_linear_model.xml")
_, pred_lin = loaded_svm_linear.predict(X_test)
acc_lin = accuracy(y_test_flat, pred_lin.ravel().astype(np.int32))
print(f"SVM (Linear) | C={loaded_svm_linear.getC():.4f} | Test Dogrulugu: %{acc_lin:.2f}")

loaded_svm_rbf = cv2.ml.SVM_load("svm_rbf_model.xml")
_, pred_rbf = loaded_svm_rbf.predict(X_test)
acc_rbf = accuracy(y_test_flat, pred_rbf.ravel().astype(np.int32))
print(f"SVM (RBF)    | C={loaded_svm_rbf.getC():.4f}, Gamma={loaded_svm_rbf.getGamma():.4f} | Test Dogrulugu: %{acc_rbf:.2f}")

loaded_rtrees = cv2.ml.RTrees_load("rtrees_model.xml")
_, pred_rt = loaded_rtrees.predict(X_test)
acc_rt = accuracy(y_test_flat, pred_rt.ravel().astype(np.int32))
print(f"RTrees       | Test Dogrulugu: %{acc_rt:.2f}")
