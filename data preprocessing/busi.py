import os
import cv2
import uuid
from tqdm import tqdm

# === CONFIGURATION ===
source_root = r"C:\Users\Pollob\Downloads\BUSI\Dataset_BUSI_with_GT"
output_root = r"C:\Users\Pollob\Downloads\BUSI\clean_dataset"
IMAGE_SIZE = (256, 256)

# Mapping BUSI class folders to numeric labels
class_map = {
    "benign": 0,
    "malignant": 1,
}

# === CREATE OUTPUT FOLDERS ===
os.makedirs(os.path.join(output_root, "images"), exist_ok=True)
for label in class_map.values():
    os.makedirs(os.path.join(output_root, "masks", str(label)), exist_ok=True)

# === PROCESSING ===
for class_name, label in class_map.items():
    input_dir = os.path.join(source_root, class_name)
    print(f"Processing class: {class_name} (label={label})")

    for filename in tqdm(os.listdir(input_dir)):
        if "_mask" in filename or not filename.endswith(".png"):
            continue

        image_path = os.path.join(input_dir, filename)
        mask_path = os.path.join(input_dir, filename.replace(".png", "_mask.png"))

        if not os.path.exists(mask_path):
            print(f"[WARNING] Missing mask for: {filename}")
            continue

        # Read image in grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"[ERROR] Could not read image: {image_path}")
            continue
        image = cv2.resize(image, IMAGE_SIZE)

        # Read mask in grayscale
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"[ERROR] Could not read mask: {mask_path}")
            continue
        mask = cv2.resize(mask, IMAGE_SIZE)

        # Save with unique id
        uid = uuid.uuid4().hex[:6]
        image_out_path = os.path.join(output_root, "images", f"{uid}.jpg")
        mask_out_path = os.path.join(output_root, "masks", str(label), f"{uid}.png")

        cv2.imwrite(image_out_path, image)
        cv2.imwrite(mask_out_path, mask)

print("\n✅ Grayscale dataset preparation complete. All files are resized and organized.")
