import os
import requests
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
import io

def download_ai_images(target_count=5000, val_split=0.1):
    print(f"Starting download of {target_count} AI-generated images...")
    
    # Paths
    train_path = "datasets/image/train/ai"
    val_path = "datasets/image/val/ai"
    
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(val_path, exist_ok=True)
    
    # Load DiffusionDB (using a subset to save time/memory)
    # '2m_first_10k' is a good balance
    print("Loading DiffusionDB dataset metadata from HuggingFace...")
    dataset = load_dataset("poloclub/diffusiondb", "2m_first_10k", split="train", streaming=True, trust_remote_code=True)
    
    count = 0
    val_count = int(target_count * val_split)
    train_target = target_count - val_count
    
    pbar = tqdm(total=target_count)
    
    for item in dataset:
        if count >= target_count:
            break
            
        try:
            # The 'image' field in DiffusionDB is a PIL Image object
            img = item['image']
            
            # Determine if it goes to train or val
            if count < val_count:
                save_dir = val_path
            else:
                save_dir = train_path
                
            img_filename = f"ai_img_{count:05d}.jpg"
            img_path = os.path.join(save_dir, img_filename)
            
            # Convert to RGB if necessary and save
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            img.save(img_path, "JPEG", quality=90)
            
            count += 1
            pbar.update(1)
            
        except Exception as e:
            print(f"\nError saving image {count}: {e}")
            continue

    print(f"\nSuccessfully downloaded {count} images!")
    print(f"Train: {train_path} ({train_target} images)")
    print(f"Val:   {val_path} ({val_count} images)")

if __name__ == "__main__":
    download_ai_images()
