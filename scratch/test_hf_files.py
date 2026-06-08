from huggingface_hub import HfApi

api = HfApi()
repo_id = "ehristoforu/dalle-3-images"
try:
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    print(f"Total files: {len(files)}")
    print("Sample files:")
    for f in files[:10]:
        print(f" - {f}")
except Exception as e:
    print(f"Error: {e}")
