import os
import sys
import glob
import json
import random
import numpy as np
import pandas as pd
import faiss

from config import get_base_dir, get_output_dir

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = get_base_dir()
OUTPUT_DIR = get_output_dir()

# Search across output dir, base dir, kaggle working
candidates_to_check = [
    OUTPUT_DIR,
    BASE_DIR,
    "/kaggle/working",
    "/content/aic_data",
    "/content/drive/MyDrive/AICBaseline",
    "."
]

FAISS_PATH = None
META_PATH = None
for p in candidates_to_check:
    if not p or not os.path.exists(p):
        continue
    if not FAISS_PATH and os.path.exists(os.path.join(p, "vector_index.faiss")):
        FAISS_PATH = os.path.join(p, "vector_index.faiss")
    if not META_PATH and os.path.exists(os.path.join(p, "metadata.json")):
        META_PATH = os.path.join(p, "metadata.json")


def find_file(base_folder: str, video_id: str, extension: str = ""):
    """Helper to locate files in flat or nested folder structure."""
    batch = video_id.split('_')[0] if '_' in video_id else ''
    p1 = os.path.join(base_folder, f"{video_id}{extension}")
    if os.path.exists(p1): return p1
    if batch:
        p2 = os.path.join(base_folder, batch, f"{video_id}{extension}")
        if os.path.exists(p2): return p2
    return None


def run_index_validation(num_samples: int = 15):
    print("=" * 70)
    print(" 🔍 AIC DATASET INDEX & METADATA VALIDATION SUITE")
    print("=" * 70)
    print(f"📁 Target Base Directory: {BASE_DIR}")
    print(f"📄 FAISS Index Path:     {FAISS_PATH}")
    print(f"📄 Metadata JSON Path:   {META_PATH}\n")

    # 1. Check file existence
    if not FAISS_PATH or not os.path.exists(FAISS_PATH):
        print(f"❌ [CRITICAL ERROR]: FAISS index file 'vector_index.faiss' not found. Run `python index.py` first.")
        sys.exit(1)
    if not META_PATH or not os.path.exists(META_PATH):
        print(f"❌ [CRITICAL ERROR]: Metadata JSON file 'metadata.json' not found. Run `python index.py` first.")
        sys.exit(1)

    # 2. Load FAISS index and Metadata
    print("⏳ Loading FAISS index and Metadata...")
    index = faiss.read_index(FAISS_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = {int(k): v for k, v in json.load(f).items()}

    total_vectors = index.ntotal
    total_meta = len(metadata)
    dimension = index.d

    print(f"✅ FAISS Total Vectors:  {total_vectors:,}")
    print(f"✅ Metadata Total Items: {total_meta:,}")
    print(f"✅ Vector Dimension:     {dimension} (OpenAI ViT-B/32 standard = 512)\n")

    # Check alignment
    if total_vectors != total_meta:
        print(f"❌ [CRITICAL ERROR]: Vector count ({total_vectors}) does not match metadata count ({total_meta})!")
        sys.exit(1)
        print(f"⚠️ MISMATCH: FAISS has {total_vectors} vectors but metadata has {total_meta} entries!")
    else:
        print("🎉 Vector count perfectly matches metadata count (1-to-1 mapping)!")

    # 3. Overall Dataset Health Metrics
    print("\n" + "-" * 70)
    print(" 📊 METADATA HEALTH AUDIT")
    print("-" * 70)

    entries_with_pts = sum(1 for m in metadata.values() if m.get("pts_time", 0.0) > 0.0)
    entries_with_objects = sum(1 for m in metadata.values() if m.get("objects"))
    entries_with_url = sum(1 for m in metadata.values() if m.get("watch_url"))
    
    unique_videos = set(m.get("video_id") for m in metadata.values())

    print(f"• Total Unique Videos Indexed:  {len(unique_videos):,}")
    print(f"• Frames with Timestamp (PTS):   {entries_with_pts:,} / {total_meta:,} ({entries_with_pts/total_meta*100:.1f}%)")
    print(f"• Frames with Detected Objects: {entries_with_objects:,} / {total_meta:,} ({entries_with_objects/total_meta*100:.1f}%)")
    print(f"• Frames with Watch URL:        {entries_with_url:,} / {total_meta:,} ({entries_with_url/total_meta*100:.1f}%)")

    # 4. Spot-Check Vector Similarity & Consistency with Raw Files
    print("\n" + "-" * 70)
    print(f" 🎯 SPOT-CHECKING {num_samples} RANDOM KEYFRAMES (RAW NPY vs FAISS INDEX)")
    print("-" * 70)

    feature_dir = os.path.join(BASE_DIR, "clip-features")
    map_dir = os.path.join(BASE_DIR, "map-keyframes")
    obj_dir = os.path.join(BASE_DIR, "objects")
    media_dir = os.path.join(BASE_DIR, "media-info")

    feature_files = glob.glob(os.path.join(feature_dir, "**", "*.npy"), recursive=True)
    if not feature_files:
        print("⚠️ Warning: No raw .npy feature files found locally to spot-check.")
        return

    test_passed = 0
    test_total = 0

    # Pick random sample videos
    sample_files = random.sample(feature_files, min(num_samples, len(feature_files)))

    for npy_path in sample_files:
        video_id = os.path.splitext(os.path.basename(npy_path))[0]
        try:
            feats = np.load(npy_path).astype("float32")
        except Exception:
            continue

        if len(feats.shape) == 1:
            feats = np.expand_dims(feats, axis=0)

        num_keyframes = feats.shape[0]
        if num_keyframes == 0:
            continue

        # Test random keyframe within this video
        k_idx = random.randint(0, num_keyframes - 1)
        k_num = k_idx + 1
        raw_vec = feats[k_idx:k_idx+1].copy()
        faiss.normalize_L2(raw_vec)

        # Query FAISS index directly with this raw vector
        scores, indices = index.search(raw_vec, 1)
        top_idx = int(indices[0][0])
        sim_score = float(scores[0][0])
        meta_entry = metadata.get(top_idx, {})

        matched_vid = meta_entry.get("video_id") == video_id
        matched_knum = meta_entry.get("keyframe_n") == k_num
        is_perfect = (sim_score >= 0.999) and matched_vid and matched_knum

        test_total += 1
        status = "✅ PASS" if is_perfect else "❌ FAIL"
        if is_perfect: test_passed += 1

        print(f"\n{status} | Video: {video_id} | Keyframe #{k_num} / {num_keyframes}")
        print(f"   • Vector Similarity: {sim_score:.6f} (Expected ~1.000000)")
        print(f"   • Retrieved FAISS ID: {top_idx} -> Video: {meta_entry.get('video_id')}, Keyframe: #{meta_entry.get('keyframe_n')}")
        print(f"   • Metadata PTS Time:  {meta_entry.get('pts_time')}s (Frame #{meta_entry.get('frame_idx')})")
        print(f"   • Detected Objects:   {meta_entry.get('objects', [])[:6]}")

    print("\n" + "=" * 70)
    print(f" 🏁 VALIDATION SUMMARY: {test_passed}/{test_total} TESTS PASSED")
    if test_passed == test_total:
        print(" 🚀 SUCCESS: Your FAISS index and metadata.json are 100% synchronized and correct!")
    else:
        print(" ⚠️ Some checks failed. Review the warnings above.")
    print("=" * 70)


if __name__ == "__main__":
    run_index_validation(num_samples=10)
