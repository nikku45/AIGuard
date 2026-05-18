
from safetensors.torch import load_file
import sys

def check_keys(file_path):
    state_dict = load_file(file_path)
    print("Keys in safetensors:")
    for k in list(state_dict.keys()):
        print(k)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        check_keys(sys.argv[1])
