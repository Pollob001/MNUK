import os
import shutil

# Set paths
image_dir = r'C:\Users\Pollob\Downloads\ISIC2017\ISIC-2017_Training_Data'
mask_dir = r'C:\Users\Pollob\Downloads\ISIC2017\ISIC-2017_Training_Part1_GroundTruth'

# Destination folders
images_dest = os.path.join(image_dir, 'images')
masks_dest = os.path.join(image_dir, 'masks')

# Create folders if not exist
os.makedirs(images_dest, exist_ok=True)
os.makedirs(masks_dest, exist_ok=True)

# Loop through all masks
for mask_file in os.listdir(mask_dir):
    if mask_file.endswith('_segmentation.png'):
        # Get base name
        base_name = mask_file.replace('_segmentation.png', '')
        mask_src = os.path.join(mask_dir, mask_file)
        mask_dest = os.path.join(masks_dest, base_name + '.png')

        # Corresponding image name
        image_name = base_name + '.jpg'
        image_src = os.path.join(image_dir, image_name)
        image_dest = os.path.join(images_dest, image_name)

        # Check if image exists
        if os.path.exists(image_src):
            shutil.copy(mask_src, mask_dest)  # Rename & move mask
            shutil.copy(image_src, image_dest)  # Move image
        else:
            print(f"⚠️ Image not found for mask: {mask_file}")

print('✅ Done. Matching image-mask pairs have been moved.')
