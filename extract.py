import os
import sys
import glob
import shutil
import subprocess
import time
from tqdm.auto import tqdm

# ==========================================
# 1. MOUNT GOOGLE DRIVE
# ==========================================
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        print("🔗 Mounting Google Drive...")
        drive.mount('/content/drive')
except ImportError:
    pass

SOURCE_ZIPS_DIR = os.environ.get("AIC_ZIPS_DIR", "/content/drive/MyDrive/AICBaseline_Zips")
LOCAL_DATASET_DIR = "/content/aic_data"

os.makedirs(LOCAL_DATASET_DIR, exist_ok=True)


def categorize_zip(filename: str) -> str:
    """Identifies the target category based on zip filename."""
    fname = filename.lower()
    if "clip-feature" in fname:
        return "clip-features"
    elif "map-keyframe" in fname:
        return "map-keyframes"
    elif "media-info" in fname:
        return "media-info"
    elif "object" in fname:
        return "objects"
    elif "keyframe" in fname:
        return "keyframes"
    elif "video" in fname:
        return "videos"
    else:
        return "misc"


def flatten_category_folder(target_dir: str):
    """
    Robust flattener: Detects and fixes any nested subfolders
    such as 'keyframes/keyframes/L22_V001' or 'objects/objects/L21_V001'
    and moves all subfolders up to the root category folder.
    """
    if not os.path.exists(target_dir):
        return

    for entry in list(os.listdir(target_dir)):
        entry_path = os.path.join(target_dir, entry)
        if os.path.isdir(entry_path) and entry.lower() in ["keyframes", "objects", "clip-features", "map-keyframes", "media-info", "videos"]:
            # Move all video folders out of the nested folder
            for sub in list(os.listdir(entry_path)):
                src = os.path.join(entry_path, sub)
                dst = os.path.join(target_dir, sub)
                if not os.path.exists(dst):
                    shutil.move(src, dst)
                else:
                    if os.path.isdir(dst) and os.path.isdir(src):
                        for f in os.listdir(src):
                            f_dst = os.path.join(dst, f)
                            if not os.path.exists(f_dst):
                                shutil.move(os.path.join(src, f), f_dst)
                        try: os.rmdir(src)
                        except Exception: pass
            try:
                os.rmdir(entry_path)
            except Exception:
                pass


def fix_all_nested_folders():
    """Scans and flattens all dataset categories in /content/aic_data."""
    print("🧹 Scanning and flattening any nested folders in /content/aic_data...")
    for cat in ["keyframes", "objects", "clip-features", "map-keyframes", "media-info", "videos"]:
        cat_dir = os.path.join(LOCAL_DATASET_DIR, cat)
        flatten_category_folder(cat_dir)
    print("✅ All folders are now completely clean and flattened!\n")


def validate_extracted_dataset(include_videos: bool = False):
    """Validates that all essential extracted categories exist and are non-empty."""
    print("🔍 Validating extracted dataset integrity in /content/aic_data...")
    essential_categories = ["keyframes", "objects", "clip-features", "map-keyframes"]
    if include_videos:
        essential_categories.append("videos")

    for cat in essential_categories:
        cat_path = os.path.join(LOCAL_DATASET_DIR, cat)
        if not os.path.exists(cat_path):
            print(f"❌ [CRITICAL ERROR]: Category folder '{cat_path}' does not exist!")
            sys.exit(1)
        sub_items = os.listdir(cat_path)
        if not sub_items:
            print(f"❌ [CRITICAL ERROR]: Category folder '{cat_path}' is empty!")
            sys.exit(1)
        print(f"  • Category '{cat}': ✅ {len(sub_items)} items found.")
    print("✅ All required dataset categories are verified and non-empty!\n")


def extract_all_zips_to_local_ssd(include_videos: bool = False):
    """
    Extracts all dataset archives from Google Drive to local SSD (/content/aic_data) in 2-3 minutes.
    Auto-exits with code 1 if any critical error occurs.
    """
    print("=" * 70)
    print(" ⚡ ULTRA-FAST LOCAL SSD DATASET EXTRACTOR")
    print("=" * 70)
    print(f"📦 Source ZIPs:      {SOURCE_ZIPS_DIR}")
    print(f"⚡ Destination SSD:  {LOCAL_DATASET_DIR}")
    print(f"🎥 Include Videos:   {include_videos} (Videos skipped by default to save 80GB+ disk)\n")

    if not os.path.exists(SOURCE_ZIPS_DIR):
        print(f"❌ [CRITICAL ERROR]: Source directory '{SOURCE_ZIPS_DIR}' not found on Google Drive.")
        print("Please verify the Google Drive path or set AIC_ZIPS_DIR environment variable.")
        sys.exit(1)

    all_zips = sorted(glob.glob(os.path.join(SOURCE_ZIPS_DIR, "*.zip")) + glob.glob(os.path.join(SOURCE_ZIPS_DIR, "*.7z")))
    if not all_zips:
        print(f"❌ [CRITICAL ERROR]: No .zip or .7z files found in '{SOURCE_ZIPS_DIR}'.")
        sys.exit(1)

    # Filter out video zips if not requested
    target_zips = []
    for z in all_zips:
        cat = categorize_zip(os.path.basename(z))
        if cat == "videos" and not include_videos:
            continue
        target_zips.append(z)

    print(f"Found {len(all_zips)} total zips. Extracting {len(target_zips)} essential zips to SSD...")

    total_start = time.time()
    for zip_path in tqdm(target_zips, desc="Extracting Archives to Local SSD"):
        zip_name = os.path.basename(zip_path)
        category = categorize_zip(zip_name)
        target_dir = os.path.join(LOCAL_DATASET_DIR, category)
        os.makedirs(target_dir, exist_ok=True)

        temp_local_zip = os.path.join(LOCAL_DATASET_DIR, f"_temp_{zip_name}")

        try:
            # 1. STREAM ZIP TO LOCAL SSD
            t0 = time.time()
            shutil.copyfile(zip_path, temp_local_zip)
            copy_time = time.time() - t0
            zip_size_mb = os.path.getsize(temp_local_zip) / (1024 * 1024)

            # 2. EXTRACT LOCALLY ON NVMe SSD
            t1 = time.time()
            cmd = ['7z', 'x', temp_local_zip, f'-o{target_dir}', '-y', '-bso0', '-bsp0']
            res = subprocess.run(cmd)
            extract_time = time.time() - t1

            if res.returncode == 0:
                flatten_category_folder(target_dir)
                tqdm.write(f"✅ {zip_name:<30} | {zip_size_mb:6.1f}MB | Copy: {copy_time:4.1f}s | Extract: {extract_time:4.1f}s -> '{category}/'")
            else:
                tqdm.write(f"❌ [CRITICAL ERROR]: Failed to extract {zip_name} (Code: {res.returncode})")
                sys.exit(1)

        except Exception as e:
            tqdm.write(f"❌ [CRITICAL ERROR] during processing of {zip_name}: {e}")
            sys.exit(1)

        finally:
            if os.path.exists(temp_local_zip):
                os.remove(temp_local_zip)

    # Final sweep to guarantee all folders are 100% flattened
    fix_all_nested_folders()

    # Validate dataset integrity
    validate_extracted_dataset(include_videos=include_videos)

    total_time = time.time() - total_start
    print("=" * 70)
    print(f" 🏁 ALL ESSENTIAL ARCHIVES EXTRACTED IN {total_time/60:.1f} MINUTES!")
    print(f" 📁 Local dataset location: {LOCAL_DATASET_DIR}")
    print(" 🚀 You can now run `index.py` at maximum NVMe speed.")
    print("=" * 70)


if __name__ == "__main__":
    extract_all_zips_to_local_ssd(include_videos=False)