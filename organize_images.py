import pandas as pd
import shutil
from pathlib import Path

# Read metadata
df = pd.read_csv('HAM10000_metadata.csv')

# Filter for our 4 classes
classes = ['mel', 'nv', 'bcc', 'bkl']
df_filtered = df[df['dx'].isin(classes)]

# Copy images
for idx, row in df_filtered.iterrows():
    image_id = row['image_id']
    lesion_class = row['dx']
    
    # Check both image folders
    for part in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
        src = Path(part) / f"{image_id}.jpg"
        if src.exists():
            dst = Path('selected_images') / lesion_class / f"{image_id}.jpg"
            shutil.copy(src, dst)
            break

print("Done! Images organized by class.")
