import os
import shutil
import random
from pathlib import Path

# Set seed for reproducibility
random.seed(42)

# Create directory structure
base_dir = Path('yolo_dataset')
for split in ['train', 'val', 'test']:
    (base_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
    (base_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

# Get all image files
image_files = list(Path('label_studio_export/images').glob('*.jpg'))
random.shuffle(image_files)

# Split ratios: 70% train, 15% val, 15% test
total = len(image_files)
train_end = int(0.70 * total)
val_end = int(0.85 * total)

splits = {
    'train': image_files[:train_end],
    'val': image_files[train_end:val_end],
    'test': image_files[val_end:]
}

# Copy files to splits
for split_name, files in splits.items():
    for img_path in files:
        img_name = img_path.name
        label_name = img_path.stem + '.txt'
        
        # Copy image
        shutil.copy(img_path, base_dir / 'images' / split_name / img_name)
        
        # Copy label
        label_path = Path('label_studio_export/labels') / label_name
        if label_path.exists():
            shutil.copy(label_path, base_dir / 'labels' / split_name / label_name)
    
    print(f"{split_name}: {len(files)} images")

print(f"\nTotal: {total} images split successfully!")
