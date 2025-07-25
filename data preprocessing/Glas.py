import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Paths
dataset_path = r"C:\Users\Pollob\Downloads\GlaS\Warwick_QU_Dataset"
output_root = r"C:\Users\Pollob\Downloads\GlaS\GlaS_Formatted"
image_output_dir = os.path.join(output_root, "images")
mask_output_dir = os.path.join(output_root, "masks")
os.makedirs(image_output_dir, exist_ok=True)
os.makedirs(mask_output_dir, exist_ok=True)

# Resize target
target_size = (512, 512)

# List images and masks
all_files = os.listdir(dataset_path)
image_files = [f for f in all_files if f.endswith('.bmp') and 'anno.bmp' not in f]
mask_files = [f for f in all_files if f.endswith('anno.bmp')]

print(f"Found {len(image_files)} image files and {len(mask_files)} mask files.")

# Main processing function
def process_and_save(image, mask, base_name):
    # Resize image and mask
    image = image.resize(target_size, Image.BILINEAR)
    mask = mask.resize(target_size, Image.NEAREST)

    # Binarize mask
    mask_np = np.array(mask)
    mask_np = np.where(mask_np > 0, 255, 0).astype(np.uint8)
    mask = Image.fromarray(mask_np, mode='L')

    # Save the processed files
    image.save(os.path.join(image_output_dir, base_name + ".jpg"))
    mask.save(os.path.join(mask_output_dir, base_name + ".png"))

# Main loop
for i, img_file in enumerate(image_files):
    base_name = os.path.splitext(img_file)[0]
    mask_file = base_name + '_anno.bmp'

    img_path = os.path.join(dataset_path, img_file)
    mask_path = os.path.join(dataset_path, mask_file)

    image = Image.open(img_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    process_and_save(image, mask, base_name)

print("✅ Processed and saved all image-mask pairs.")