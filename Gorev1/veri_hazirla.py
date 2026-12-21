import os
import random
import shutil
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)

source_dir = "."
output_dir = "../hazir_veri_seti"

classes = ["airplanes", "Motorbikes", "watch", "bonsai", "butterfly"]
max_images_per_class = 100

file_paths = []
labels = []

for cls in classes:
    cls_path = os.path.join(source_dir, cls)
    images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    selected_images = images[:max_images_per_class]
    
    for img in selected_images:
        file_paths.append(os.path.join(cls_path, img))
        labels.append(cls)

X_train, X_test, y_train, y_test = train_test_split(
    file_paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

def copy_files(files, lbls, split_name):
    for f_path, label in zip(files, lbls):
        dest_dir = os.path.join(output_dir, split_name, label)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy(f_path, os.path.join(dest_dir, os.path.basename(f_path)))

copy_files(X_train, y_train, "train")
copy_files(X_test, y_test, "test")

print(f"Islem tamam! Toplam Egitim: {len(X_train)}, Toplam Test: {len(X_test)}")
