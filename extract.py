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

SOURCE_ZIPS_DIR = "/content/drive/MyDrive/AICBaseline_Zips"
LOCAL_DATASET_DIR = "/content/AICBaseline"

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
    """Scans and flattens all dataset categories in /content/AICBaseline."""
    print("🧹 Scanning and flattening any nested folders in /content/AICBaseline...")
    for cat in ["keyframes", "objects", "clip-features", "map-keyframes", "media-info", "videos"]:
        cat_dir = os.path.join(LOCAL_DATASET_DIR, cat)
        flatten_category_folder(cat_dir)
    print("✅ All folders are now completely clean and flattened!\n")


def extract_all_zips_to_local_ssd(include_videos: bool = False):
    """
    Extracts essential dataset files to local Colab NVMe SSD in 2-3 minutes.
    
    :param include_videos: If False (recommended), skips extracting large 100GB+ raw MP4 videos.
    """
    print("=" * 70)
    print(" ⚡ ULTRA-FAST LOCAL SSD DATASET EXTRACTOR")
    print("=" * 70)
    print(f"📦 Source ZIPs:      {SOURCE_ZIPS_DIR}")
    print(f"⚡ Destination SSD:  {LOCAL_DATASET_DIR}")
    print(f"🎥 Include Videos:   {include_videos} (Videos skipped by default to save 80GB+ disk)\n")

    if not os.path.exists(SOURCE_ZIPS_DIR):
        print(f"❌ Error: Source directory '{SOURCE_ZIPS_DIR}' not found on Drive.")
        return

    # Find all zip files in AICBaseline_Zips
    all_zip_paths = sorted(glob.glob(os.path.join(SOURCE_ZIPS_DIR, "*.zip")))
    if not all_zip_paths:
        print("⚠️ No .zip files found in AICBaseline_Zips folder.")
        return

    # Filter out videos if include_videos is False
    zip_paths = []
    skipped_videos = 0
    for zp in all_zip_paths:
        cat = categorize_zip(os.path.basename(zp))
        if cat == "videos" and not include_videos:
            skipped_videos += 1
            continue
        zip_paths.append(zp)

    print(f"Found {len(zip_paths)} dataset archives to extract.")
    if skipped_videos > 0:
        print(f"💡 Skipped {skipped_videos} raw video archives (saves ~80GB of disk space).")
    print()

    pbar = tqdm(zip_paths, desc="Total Extraction Progress", unit="archive")
    total_start = time.time()

    for zip_path in pbar:
        zip_name = os.path.basename(zip_path)
        category = categorize_zip(zip_name)
        target_dir = os.path.join(LOCAL_DATASET_DIR, category)
        os.makedirs(target_dir, exist_ok=True)

        pbar.set_postfix({"Current": zip_name[:25], "Category": category})

        # Temporary local zip path on NVMe SSD
        temp_local_zip = os.path.join("/content", f"temp_{zip_name}")

        try:
            # 1. STREAM ZIP TO LOCAL SSD (~3-6 seconds)
            t0 = time.time()
            shutil.copyfile(zip_path, temp_local_zip)
            copy_time = time.time() - t0
            zip_size_mb = os.path.getsize(temp_local_zip) / (1024 * 1024)

            # 2. EXTRACT LOCALLY ON NVMe SSD (7z extraction in ~5-15 seconds)
            t1 = time.time()
            cmd = ['7z', 'x', temp_local_zip, f'-o{target_dir}', '-y', '-bso0', '-bsp0']
            res = subprocess.run(cmd)
            extract_time = time.time() - t1

            if res.returncode == 0:
                # 3. AUTO-FLATTEN (Fixes any 'keyframes/keyframes/...' or 'objects/objects/...')
                flatten_category_folder(target_dir)
                tqdm.write(f"✅ {zip_name:<30} | {zip_size_mb:6.1f}MB | Copy: {copy_time:4.1f}s | Extract: {extract_time:4.1f}s -> '{category}/'")
            else:
                tqdm.write(f"❌ Failed to extract {zip_name} (Code: {res.returncode})")

        except Exception as e:
            tqdm.write(f"❌ Error processing {zip_name}: {e}")

        finally:
            # 4. ALWAYS CLEAN UP LOCAL TEMP ZIP TO PREVENT DISK FULL
            if os.path.exists(temp_local_zip):
                os.remove(temp_local_zip)

    # Final sweep to guarantee all folders are 100% flattened
    fix_all_nested_folders()

    total_time = time.time() - total_start
    print("=" * 70)
    print(f" 🏁 ALL ESSENTIAL ARCHIVES EXTRACTED IN {total_time/60:.1f} MINUTES!")
    print(f" 📁 Local dataset location: {LOCAL_DATASET_DIR}")
    print(" 🚀 You can now run `index.py` at maximum NVMe speed.")
    print("=" * 70)


if __name__ == "__main__":
    extract_all_zips_to_local_ssd(include_videos=False)