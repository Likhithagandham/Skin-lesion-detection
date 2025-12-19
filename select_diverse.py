import random
import shutil
from pathlib import Path

# Set seed for reproducibility
random.seed(42)

classes = ['mel', 'nv', 'bcc', 'bkl']
images_per_class = 100

# Create output folder
Path('annotation_dataset').mkdir(exist_ok=True)

for cls in classes:
    # Get all images for this class
    src_folder = Path('selected_images') / cls
    images = list(src_folder.glob('*.jpg'))
    
    # Randomly select diverse images
    selected = random.sample(images, min(images_per_class, len(images)))
    
    # Create class folder
    dst_folder = Path('annotation_dataset') / cls
    dst_folder.mkdir(exist_ok=True)
    
    # Copy selected images
    for img in selected:
        shutil.copy(img, dst_folder / img.name)
    
    print(f"{cls}: {len(selected)} images selected")

print(f"\nTotal: {images_per_class * len(classes)} images ready for annotation!")
