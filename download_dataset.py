import kagglehub
import shutil
import os
import urllib.request
import numpy as np
from PIL import Image

def check_internet():
    try:
        urllib.request.urlopen('https://www.kaggle.com', timeout=3)
        return True
    except:
        return False

def generate_dummy_data(dest_dir):
    print("Generating a small dummy dataset for testing the pipeline...")
    classes = ['NORMAL', 'PNEUMONIA']
    splits = {'train': 10, 'val': 4, 'test': 4}
    
    for split, num_imgs in splits.items():
        for cls in classes:
            dir_path = os.path.join(dest_dir, split, cls)
            os.makedirs(dir_path, exist_ok=True)
            for i in range(num_imgs):
                # Create a random noise image (chest x-ray like grayscale)
                img_array = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
                img = Image.fromarray(img_array, mode='L')
                img.save(os.path.join(dir_path, f"dummy_{i}.jpeg"))
                
    print(f"Dummy dataset generated at {dest_dir}. You can now run the pipeline.")

def main():
    dest_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'raw')
    
    if check_internet():
        print("Internet connection to Kaggle detected. Downloading true dataset...")
        try:
            path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
            print(f"Dataset downloaded to: {path}")
            
            source_chest_xray = os.path.join(path, 'chest_xray')
            if os.path.exists(source_chest_xray):
                print("Moving files to data/raw...")
                for split in ['train', 'val', 'test']:
                    src = os.path.join(source_chest_xray, split)
                    dst = os.path.join(dest_dir, split)
                    if os.path.exists(src):
                        if os.path.exists(dst):
                            shutil.rmtree(dst)
                        shutil.copytree(src, dst)
                print("True Dataset successfully set up in data/raw/")
                return
        except Exception as e:
            print(f"Failed to download from Kaggle: {e}")
            print("Falling back to dummy data generation.\\n")
    else:
        print("Warning: Cannot reach Kaggle.com from this environment.")
        print("This could be due to a proxy, network restriction, or firewall.")
        print("Please download manually at: https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia")
        print("Falling back to dummy data generation for testing purposes.\\n")
        
    generate_dummy_data(dest_dir)

if __name__ == "__main__":
    main()
