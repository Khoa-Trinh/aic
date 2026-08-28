import os
import glob

def find_kaggle_dataset_dir():
    """
    Auto-detects the AIC dataset path mounted inside /kaggle/input/.
    Scans for directories containing 'clip-features', 'keyframes', or 'vector_index.faiss'.
    """
    if os.path.exists("/kaggle/input"):
        # Check direct children in /kaggle/input/
        for candidate in sorted(glob.glob("/kaggle/input/*")):
            if os.path.isdir(candidate):
                if any(os.path.exists(os.path.join(candidate, folder)) for folder in ["clip-features", "keyframes", "vector_index.faiss"]):
                    return candidate
                # Check 1 level deeper (if zip created a nested root folder)
                for sub in sorted(glob.glob(os.path.join(candidate, "*"))):
                    if os.path.isdir(sub):
                        if any(os.path.exists(os.path.join(sub, folder)) for folder in ["clip-features", "keyframes", "vector_index.faiss"]):
                            return sub
    return None


def get_base_dir() -> str:
    """
    Resolves the dataset directory path automatically across:
    1. AIC_BASE_DIR environment variable
    2. Kaggle (/kaggle/input/...)
    3. Google Colab (/content/aic_data or /content/AICBaseline)
    4. Local directory
    """
    env_dir = os.environ.get("AIC_BASE_DIR")
    if env_dir and os.path.exists(env_dir):
        return env_dir

    kaggle_dir = find_kaggle_dataset_dir()
    if kaggle_dir:
        return kaggle_dir

    for candidate in ["/content/aic_data", "/content/AICBaseline", "/content/drive/MyDrive/AICBaseline", "."]:
        if os.path.exists(candidate):
            return candidate

    return "/kaggle/input" if os.path.exists("/kaggle/input") else "/content/aic_data"


def get_output_dir() -> str:
    """
    Resolves writable directory for saving/loading generated FAISS index and metadata.
    On Kaggle: /kaggle/working/
    On Colab: /content/aic_data/
    Local: ./
    """
    env_out = os.environ.get("AIC_OUTPUT_DIR")
    if env_out and os.path.exists(env_out):
        return env_out

    if os.path.exists("/kaggle/working"):
        return "/kaggle/working"
    if os.path.exists("/content"):
        return "/content/aic_data"
    return "."
