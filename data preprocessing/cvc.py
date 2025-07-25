import os
import numpy as np
from PIL import Image
from tqdm import tqdm

def save_dataset_from_npy(root, split='train', cross='1', output_dir='converted_dataset'):
    """
    Converts .npy images and masks to image files and saves them
    in the format:
        <output_dir>/
        ├── images/
        │   ├── 000001.jpg
        └── masks/
            ├── 0/
            ├── 1/

    Args:
        root (str): Directory containing 'train_data_1.npy' and 'train_label_1.npy'.
        split (str): One of ['train', 'val', 'test'].
        cross (str): Cross-validation fold suffix.
        output_dir (str): Output folder for formatted dataset.
    """
    img_save_dir = os.path.join(output_dir, 'images')
    mask0_dir = os.path.join(output_dir, 'masks', '0')
    mask1_dir = os.path.join(output_dir, 'masks', '1')

    os.makedirs(img_save_dir, exist_ok=True)
    os.makedirs(mask0_dir, exist_ok=True)
    os.makedirs(mask1_dir, exist_ok=True)

    # Load npy files
    img_data = np.load(os.path.join(root, f'datamodel/{split}_data_{cross}.npy'))
    mask_data = np.load(os.path.join(root, f'datamodel/{split}_label_{cross}.npy'))

    for idx in tqdm(range(len(img_data)), desc=f'Converting {split} set'):
        img = img_data[idx]
        mask = mask_data[idx]
        mask = np.where(mask > 200, 1, 0).astype(np.uint8)

        # Save image
        img_pil = Image.fromarray(np.uint8(img))
        img_name = f"{split}_{idx:06d}.jpg"
        img_pil.save(os.path.join(img_save_dir, img_name))

        # Save mask for class 1 (polyp)
        mask1 = Image.fromarray((mask == 1).astype(np.uint8) * 255)
        mask1.save(os.path.join(mask1_dir, img_name.replace('.jpg', '.png')))

        # Optionally save mask for class 0 (background) if needed
        # mask0 = Image.fromarray((mask == 0).astype(np.uint8) * 255)
        # mask0.save(os.path.join(mask0_dir, img_name.replace('.jpg', '.png')))

if __name__ == '__main__':
    save_dataset_from_npy(
        root='C:/Users/Pollob/Downloads/CVC/CVC-ClinicDB',
        split='train',
        cross='1',
        output_dir='C:/Users/Pollob/Downloads/CVC/CVC-ClinicDB_Converted'
    )
    save_dataset_from_npy(
        root='C:/Users/Pollob/Downloads/CVC/CVC-ClinicDB',
        split='val',
        cross='1',
        output_dir='C:/Users/Pollob/Downloads/CVC/CVC-ClinicDB_Converted'
    )
    save_dataset_from_npy(
        root='C:/Users/Pollob/Downloads/CVC/CVC-ClinicDB',
        split='test',
        cross='1',
        output_dir='C:/Users/Pollob/Downloads/CVC/CVC-ClinicDB_Converted'
    )
