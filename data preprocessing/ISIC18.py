import os
import sys

image_dir = r"C:\Users\Pollob\Downloads\ISICDATA\image"
mask_dir = r"C:\Users\Pollob\Downloads\ISICDATA\mask"

# Check if directories exist
if not os.path.exists(image_dir):
    print(f"❌ Image directory not found: {image_dir}")
    sys.exit(1)

if not os.path.exists(mask_dir):
    print(f"❌ Mask directory not found: {mask_dir}")
    sys.exit(1)

# Proceed with renaming
image_files = [f for f in os.listdir(image_dir) if f.endswith(".jpg")]
image_basenames = [os.path.splitext(f)[0] for f in image_files]

renamed_count = 0

for base in image_basenames:
    old_mask = os.path.join(mask_dir, f"{base}_segmentation.png")
    new_mask = os.path.join(mask_dir, f"{base}.png")
    if os.path.exists(old_mask):
        os.rename(old_mask, new_mask)
        renamed_count += 1
    else:
        print(f"⚠️ Mask not found for {base}")

print(f"\n✅ Completed: Renamed {renamed_count} mask files.")
