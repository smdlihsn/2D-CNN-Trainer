import os
import shutil
from PIL import Image

# --- CONFIGURATION ---
SOURCE_DIR = "raw-img"
DEST_DIR = "dataset128RGBfull_squarecropped"
LIMIT = 200000
IMAGE_SIZE = (128, 128)

def crop_and_resize(img, target_size):
    width, height = img.size
    short_side = min(width, height)
    
    # Calculate crop coordinates (centered)
    left = (width - short_side) // 2
    top = (height - short_side) // 2
    right = left + short_side
    bottom = top + short_side
    
    img = img.crop((left, top, right, bottom))
    img = img.resize(target_size, Image.LANCZOS)
    return img

# 1. Create the destination root if it doesn't exist
if not os.path.exists(DEST_DIR):
    os.makedirs(DEST_DIR)
    print(f"Created destination directory: {DEST_DIR}")

# 2. Iterate through each breed/class folder
subfolders = [f for f in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, f))]
print(f"Found {len(subfolders)} subfolders. Starting copy...")

for folder in subfolders:
    source_path = os.path.join(SOURCE_DIR, folder)
    dest_path = os.path.join(DEST_DIR, folder)
    
    os.makedirs(dest_path, exist_ok=True)
    
    files = os.listdir(source_path)
    files.sort()
    files_to_copy = files[:LIMIT]
    
    for filename in files_to_copy:
        src_file = os.path.join(source_path, filename)
        dst_file = os.path.join(dest_path, filename)
        
        try:
            with Image.open(src_file) as img:
                img = img.convert("RGB")
                #img = img.resize(IMAGE_SIZE, Image.LANCZOS)
                img = crop_and_resize(img, IMAGE_SIZE)
                img.save(dst_file+'.jpg')
        except Exception as e:
            # Fall back to plain copy if the file isn't a valid image
            shutil.copy2(src_file, dst_file)
            print(f"  Warning: could not resize {filename}, copied as-is ({e})")
        
    print(f"Done: {folder} ({len(files_to_copy)} images copied)")

print("\nTask Complete!")