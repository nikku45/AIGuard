import os
import shutil
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

def download_dalle3_images(target_count=250, val_split=0.2):
    """
    Downloads DALL-E 3 images from HuggingFace (ehristoforu/dalle-3-images)
    directly using huggingface_hub and saves them to datasets/image/train/ai/ and
    datasets/image/benchmark/ai/.
    """
    print(f"Starting download of {target_count} DALL-E 3 images...")
    
    # Paths
    train_path = "datasets/image/train/ai"
    benchmark_path = "datasets/image/benchmark/ai"
    
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(benchmark_path, exist_ok=True)
    
    print("Listing files in ehristoforu/dalle-3-images dataset repository...")
    api = HfApi()
    repo_id = "ehristoforu/dalle-3-images"
    
    try:
        all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    except Exception as e:
        print(f"Error listing files: {e}")
        return
        
    # Filter only full images (exclude thumbnail/readme/metadata)
    image_files = [
        f for f in all_files 
        if f.startswith("images/") and f.endswith(".jpg") and "_thumb" not in f
    ]
    
    print(f"Found {len(image_files)} full images in the repository.")
    
    count = 0
    benchmark_count = int(target_count * val_split)
    train_target = target_count - benchmark_count
    
    # Limit to the smaller of target_count or available files
    actual_target = min(target_count, len(image_files))
    benchmark_count = min(benchmark_count, int(actual_target * val_split))
    train_target = actual_target - benchmark_count
    
    print(f"Targeting: {actual_target} images (Benchmark: {benchmark_count}, Train: {train_target})")
    
    pbar = tqdm(total=actual_target)
    
    for i, file_in_repo in enumerate(image_files[:actual_target]):
        try:
            # Download file using huggingface_hub
            cached_path = hf_hub_download(
                repo_id=repo_id,
                filename=file_in_repo,
                repo_type="dataset"
            )
            
            # Determine destination
            if count < benchmark_count:
                save_dir = benchmark_path
                img_filename = f"dalle3_bench_{count:05d}.jpg"
            else:
                save_dir = train_path
                img_filename = f"dalle3_train_{count:05d}.jpg"
                
            dest_path = os.path.join(save_dir, img_filename)
            
            # Copy file from HuggingFace local cache to our destination
            shutil.copy(cached_path, dest_path)
            
            count += 1
            pbar.update(1)
            
        except Exception as e:
            print(f"\nError downloading/copying {file_in_repo}: {e}")
            continue

    print(f"\nSuccessfully downloaded {count} DALL-E 3 images!")
    print(f"Benchmark: {benchmark_path} ({benchmark_count} images)")
    print(f"Train:     {train_path} ({train_target} images)")

if __name__ == "__main__":
    download_dalle3_images()
