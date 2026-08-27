import os
import sys
import glob
import json
import shutil
from collections import Counter
import numpy as np
import pandas as pd
import faiss
from tqdm.auto import tqdm

# ==========================================
# PATH CONFIGURATION
# ==========================================
LOCAL_BASE = os.environ.get("AIC_LOCAL_DIR", "/content/aic_data")
DRIVE_BASE = os.environ.get("AIC_DRIVE_DIR", "/content/drive/MyDrive/AICBaseline")

# Ensure destination folders exist
os.makedirs(LOCAL_BASE, exist_ok=True)
if os.path.exists("/content/drive/MyDrive"):
    os.makedirs(DRIVE_BASE, exist_ok=True)


# ==========================================
# OPTIMIZED DATASET INDEXER
# ==========================================
class FastAICDatasetIndexer:
    def __init__(self, dimension: int = 512):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.id_to_metadata = {}

    def _find_file(self, base_folder: str, video_id: str, extension: str = ""):
        """Finds file path whether stored in flat or batch-nested directory."""
        batch = video_id.split('_')[0] if '_' in video_id else ''
        
        # 1. Flat check: base/video_id.ext or base/video_id
        p1 = os.path.join(base_folder, f"{video_id}{extension}")
        if os.path.exists(p1):
            return p1
            
        # 2. Nested check: base/L22/video_id.ext or base/L22/video_id
        if batch:
            p2 = os.path.join(base_folder, batch, f"{video_id}{extension}")
            if os.path.exists(p2):
                return p2
                
        return None

    def build_index(
        self,
        features_dir: str,
        map_keyframes_dir: str,
        objects_dir: str,
        media_info_dir: str,
        score_threshold: float = 0.20
    ):
        print(f"📁 Features Dir:      {features_dir}")
        print(f"📁 Map Keyframes Dir: {map_keyframes_dir}")
        print(f"📁 Objects Dir:       {objects_dir}")
        print(f"📁 Media Info Dir:    {media_info_dir}\n")

        for d_name, d_path in [("Features", features_dir), ("Map Keyframes", map_keyframes_dir), ("Objects", objects_dir)]:
            if not os.path.exists(d_path):
                print(f"❌ [CRITICAL ERROR]: Required dataset folder '{d_path}' ({d_name}) is missing!")
                print("Run `python extract.py` first to extract the archives to /content/aic_data.")
                sys.exit(1)

        feature_files = sorted(glob.glob(os.path.join(features_dir, "**", "*.npy"), recursive=True))
        if not feature_files:
            print(f"❌ [CRITICAL ERROR]: No .npy feature files found in '{features_dir}'.")
            sys.exit(1)

        print(f"Found {len(feature_files)} feature files. Building index on NVMe SSD...")

        all_features = []
        current_faiss_id = 0

        # Main progress bar for all video files
        pbar = tqdm(feature_files, desc="Indexing Videos", unit="video")

        for npy_path in pbar:
            video_id = os.path.splitext(os.path.basename(npy_path))[0]
            pbar.set_postfix({"Current Video": video_id})

            # 1. Load CLIP features (.npy)
            try:
                feats = np.load(npy_path).astype("float32")
            except Exception as e:
                continue

            if len(feats.shape) == 1:
                feats = np.expand_dims(feats, axis=0)
            faiss.normalize_L2(feats)
            all_features.append(feats)

            # 2. Load map-keyframe CSV (handles flat and nested layout)
            csv_path = self._find_file(map_keyframes_dir, video_id, ".csv")
            map_df = None
            if csv_path and os.path.exists(csv_path):
                try:
                    map_df = pd.read_csv(csv_path)
                    map_df.columns = [c.strip().lower() for c in map_df.columns]
                except Exception:
                    pass

            # 3. Load media-info JSON (handles flat and nested layout)
            media_info_path = self._find_file(media_info_dir, video_id, ".json")
            video_title, watch_url = "", ""
            if media_info_path and os.path.exists(media_info_path):
                try:
                    with open(media_info_path, "r", encoding="utf-8") as f:
                        media_data = json.load(f)
                        video_title = media_data.get("title", "")
                        watch_url = media_data.get("watch_url", "")
                except Exception:
                    pass

            # 4. Locate object JSON folder for this video (flat or nested)
            video_obj_dir = self._find_file(objects_dir, video_id, "")
            available_obj_files = set()
            if video_obj_dir and os.path.exists(video_obj_dir):
                available_obj_files = set(os.listdir(video_obj_dir))

            # 5. Process keyframes
            num_keyframes = feats.shape[0]
            for row_idx in range(num_keyframes):
                keyframe_n = row_idx + 1

                pts_time, frame_idx = 0.0, 0
                if map_df is not None and row_idx < len(map_df):
                    row = map_df.iloc[row_idx]
                    p_col = "pts_time" if "pts_time" in map_df.columns else ("time" if "time" in map_df.columns else None)
                    f_col = "frame_idx" if "frame_idx" in map_df.columns else ("frame" if "frame" in map_df.columns else None)
                    
                    if p_col: pts_time = float(row[p_col])
                    if f_col: frame_idx = int(row[f_col])

                # Read object JSON
                detected_entities = []
                for pad_name in [f"{keyframe_n:03d}.json", f"{keyframe_n}.json", f"{keyframe_n:04d}.json"]:
                    if pad_name in available_obj_files:
                        try:
                            with open(os.path.join(video_obj_dir, pad_name), "r", encoding="utf-8") as f:
                                obj_data = json.load(f)
                                scores = obj_data.get("detection_scores", [])
                                entities = obj_data.get("detection_class_entities", [])
                                for entity, score in zip(entities, scores):
                                    if float(score) >= score_threshold:
                                        ent_clean = str(entity).strip().lower()
                                        detected_entities.append(ent_clean)
                            break
                        except Exception:
                            pass

                # Store both unique objects list and detailed counts
                obj_counts = dict(Counter(detected_entities))

                self.id_to_metadata[current_faiss_id] = {
                    "video_id": video_id,
                    "keyframe_n": keyframe_n,
                    "frame_idx": frame_idx,
                    "pts_time": pts_time,
                    "title": video_title,
                    "watch_url": watch_url,
                    "objects": list(set(detected_entities)),
                    "object_counts": obj_counts
                }
                current_faiss_id += 1

        print("\nStacking vectors into FAISS...")
        stacked_features = np.vstack(all_features)
        self.index.add(stacked_features)
        print(f"Done! {self.index.ntotal:,} total keyframe vectors indexed.")

    def save(self):
        print("\n" + "=" * 70)
        print(" 💾 SAVING FAISS INDEX & METADATA (OVERWRITING OLD VERSIONS)")
        print("=" * 70)

        # 1. Paths on Google Drive and Local SSD
        drive_index = f"{DRIVE_BASE}/vector_index.faiss"
        drive_meta = f"{DRIVE_BASE}/metadata.json"
        local_index = f"{LOCAL_BASE}/vector_index.faiss"
        local_meta = f"{LOCAL_BASE}/metadata.json"

        # Explicitly remove old files to ensure a clean slate
        for fpath in [drive_index, drive_meta, local_index, local_meta]:
            if os.path.exists(fpath):
                try:
                    os.remove(fpath)
                except Exception:
                    pass

        # 2. Save directly to Google Drive (Permanent Cloud Storage)
        print(f" -> Saving clean index to Google Drive: '{drive_index}'...")
        faiss.write_index(self.index, drive_index)
        
        print(f" -> Saving clean meta to Google Drive:  '{drive_meta}'...")
        with open(drive_meta, "w", encoding="utf-8") as f:
            json.dump(self.id_to_metadata, f)

        # 3. Save local copy on SSD for instant querying
        print(f" -> Caching local copy:                 '{local_index}'...")
        faiss.write_index(self.index, local_index)
        with open(local_meta, "w", encoding="utf-8") as f:
            json.dump(self.id_to_metadata, f)

        print("\n🎉 Indexing Complete! Fresh FAISS index and metadata.json are saved.")


# ==========================================
# RUNTIME EXECUTION
# ==========================================
if __name__ == "__main__":
    indexer = FastAICDatasetIndexer(dimension=512)

    indexer.build_index(
        features_dir=f"{LOCAL_BASE}/clip-features",
        map_keyframes_dir=f"{LOCAL_BASE}/map-keyframes",
        objects_dir=f"{LOCAL_BASE}/objects",
        media_info_dir=f"{LOCAL_BASE}/media-info",
        score_threshold=0.20
    )

    indexer.save()