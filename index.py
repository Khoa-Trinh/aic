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

from config import get_base_dir, get_output_dir, get_dataset_layout, list_kaggle_input_tree

# ==========================================
# PATH CONFIGURATION
# ==========================================
LOCAL_BASE = get_base_dir()
OUTPUT_BASE = get_output_dir()
DRIVE_BASE = os.environ.get("AIC_DRIVE_DIR", "/content/drive/MyDrive/AICBaseline")

# Ensure destination folders exist
os.makedirs(OUTPUT_BASE, exist_ok=True)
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
        if not base_folder or not os.path.exists(base_folder):
            return None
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

        for d_name, d_path in [("Features (clip-features)", features_dir), ("Map Keyframes (map-keyframes)", map_keyframes_dir), ("Objects (objects)", objects_dir)]:
            if not d_path or not os.path.exists(d_path):
                print(f"❌ [CRITICAL ERROR]: Required dataset folder for '{d_name}' was not found!")
                if os.path.exists("/kaggle/input"):
                    print("\n📂 Current contents of /kaggle/input/:")
                    print(list_kaggle_input_tree())
                    print("\n💡 Please make sure you have attached your dataset in Kaggle notebook settings (Right Sidebar -> Add Data).")
                sys.exit(1)

        feature_files = sorted(glob.glob(os.path.join(features_dir, "**", "*.npy"), recursive=True))
        if not feature_files:
            print(f"❌ [CRITICAL ERROR]: No .npy feature files found in '{features_dir}'.")
            sys.exit(1)

        print(f"Found {len(feature_files)} feature files. Building index on NVMe SSD...")

        all_features = []
        current_faiss_id = 0

        # Main progress bar for all video files
        self.unique_detector_entities = set()

        for fpath in tqdm(feature_files, desc="Indexing Video Keyframes"):
            try:
                feats = np.load(fpath).astype("float32")
            except Exception as e:
                print(f"⚠️ Error loading feature file {fpath}: {e}")
                continue

            if feats.ndim != 2 or feats.shape[1] != self.dimension:
                print(f"⚠️ Skipping {fpath}: Expected shape (N, {self.dimension}), got {feats.shape}")
                continue

            # Normalize features for Cosine Similarity (Inner Product)
            faiss.normalize_L2(feats)
            all_features.append(feats)

            # Extract video_id from filename (e.g. 'L21_V001.npy' -> 'L21_V001')
            video_id = os.path.splitext(os.path.basename(fpath))[0]

            # 1. Locate map_keyframes CSV (flat or nested)
            map_path = self._find_file(map_keyframes_dir, video_id, ".csv")
            map_df = None
            if map_path and os.path.exists(map_path):
                try:
                    map_df = pd.read_csv(map_path)
                except Exception:
                    pass

            # 2. Locate media_info JSON (flat or nested)
            media_info_path = self._find_file(media_info_dir, video_id, ".json")
            video_title, watch_url, video_author, video_keywords, video_date = "", "", "", [], ""
            if media_info_path and os.path.exists(media_info_path):
                try:
                    with open(media_info_path, "r", encoding="utf-8") as f:
                        media_data = json.load(f)
                        video_title = media_data.get("title", "")
                        watch_url = media_data.get("watch_url", "")
                        video_author = media_data.get("author", "")
                        video_keywords = media_data.get("keywords", [])
                        video_date = media_data.get("publish_date", "")
                except Exception:
                    pass

            if not hasattr(self, 'video_info_map'):
                self.video_info_map = {}
            self.video_info_map[video_id] = {
                "title": video_title,
                "author": video_author,
                "keywords": video_keywords,
                "publish_date": video_date,
                "watch_url": watch_url
            }

            # 3. Locate object JSON folder for this video (flat or nested)
            video_obj_dir = self._find_file(objects_dir, video_id, "")
            available_obj_files = set()
            if video_obj_dir and os.path.exists(video_obj_dir):
                available_obj_files = set(os.listdir(video_obj_dir))

            # 4. Process keyframes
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

                # Read object JSON & Bounding Box Spatial Layout
                detected_entities = []
                salient_entities = []
                person_x_centers = []
                person_synonyms = {"person", "man", "woman", "boy", "girl", "human body"}

                for pad_name in [f"{keyframe_n:03d}.json", f"{keyframe_n}.json", f"{keyframe_n:04d}.json"]:
                    if pad_name in available_obj_files:
                        try:
                            with open(os.path.join(video_obj_dir, pad_name), "r", encoding="utf-8") as f:
                                obj_data = json.load(f)
                                scores = obj_data.get("detection_scores", [])
                                entities = obj_data.get("detection_class_entities", [])
                                boxes = obj_data.get("detection_boxes", [])

                                for i, (entity, score) in enumerate(zip(entities, scores)):
                                    s_val = float(score)
                                    if s_val >= score_threshold:
                                        ent_clean = str(entity).strip().lower()
                                        
                                        # Bounding Box Area & Center Geometry
                                        box = [float(c) for c in boxes[i]] if i < len(boxes) else [0.0, 0.0, 1.0, 1.0]
                                        ymin, xmin, ymax, xmax = box
                                        area = max(0.0, (ymax - ymin) * (xmax - xmin))
                                        center_x = (xmin + xmax) / 2.0

                                        # Skip sub-1% pixel noise unless confidence is very high
                                        if area < 0.01 and s_val < 0.35:
                                            continue

                                        detected_entities.append(ent_clean)
                                        self.unique_detector_entities.add(ent_clean)

                                        # Salient foreground objects (area >= 3% of frame)
                                        if area >= 0.03:
                                            salient_entities.append(ent_clean)

                                        # Track person horizontal spacing for row/lineup detection
                                        if ent_clean in person_synonyms and area >= 0.015:
                                            person_x_centers.append(center_x)
                            break
                        except Exception:
                            pass

                # Detect if people are arranged in a horizontal row
                people_in_row = False
                person_span = 0.0
                if len(person_x_centers) >= 4:
                    person_span = max(person_x_centers) - min(person_x_centers)
                    if person_span >= 0.50:
                        people_in_row = True

                obj_counts = dict(Counter(detected_entities))
                salient_counts = dict(Counter(salient_entities))

                self.id_to_metadata[current_faiss_id] = {
                    "video_id": video_id,
                    "keyframe_n": keyframe_n,
                    "frame_idx": frame_idx,
                    "pts_time": pts_time,
                    "title": video_title,
                    "author": video_author,
                    "watch_url": watch_url,
                    "objects": list(obj_counts.keys()),
                    "object_counts": obj_counts,
                    "spatial_info": {
                        "people_in_row": people_in_row,
                        "person_span": float(person_span),
                        "salient_objects": list(salient_counts.keys()),
                        "salient_counts": salient_counts
                    }
                }
                current_faiss_id += 1

        if not all_features:
            print("❌ No valid features loaded.")
            return

        print("\nStacking vectors into FAISS...")
        stacked_features = np.vstack(all_features)
        self.index.add(stacked_features)
        print(f"Done! {self.index.ntotal:,} total keyframe vectors indexed.")
        print(f"🏷️ Extracted {len(self.unique_detector_entities)} unique canonical detector classes across dataset.")

    def save(self):
        print("\n" + "=" * 70)
        print(" 💾 SAVING FAISS INDEX & METADATA (OVERWRITING OLD VERSIONS)")
        print("=" * 70)

        # 1. Paths on Google Drive and Local SSD / Kaggle Working Dir
        drive_index = f"{DRIVE_BASE}/vector_index.faiss"
        drive_meta = f"{DRIVE_BASE}/metadata.json"
        drive_vocab = f"{DRIVE_BASE}/detector_vocabulary.json"
        drive_vinfo = f"{DRIVE_BASE}/video_info_map.json"
        local_index = f"{OUTPUT_BASE}/vector_index.faiss"
        local_meta = f"{OUTPUT_BASE}/metadata.json"
        local_vocab = f"{OUTPUT_BASE}/detector_vocabulary.json"
        local_vinfo = f"{OUTPUT_BASE}/video_info_map.json"

        # Explicitly remove old files to ensure a clean slate
        for fpath in [drive_index, drive_meta, drive_vocab, drive_vinfo, local_index, local_meta, local_vocab, local_vinfo]:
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

        vinfo_map = getattr(self, 'video_info_map', {})
        if vinfo_map:
            print(f" -> Saving video metadata map ({len(vinfo_map)} videos) to Google Drive: '{drive_vinfo}'...")
            with open(drive_vinfo, "w", encoding="utf-8") as f:
                json.dump(vinfo_map, f, indent=2)

        vocab_list = sorted(list(getattr(self, 'unique_detector_entities', [])))
        if vocab_list:
            print(f" -> Saving detector vocabulary ({len(vocab_list)} classes) to Google Drive: '{drive_vocab}'...")
            with open(drive_vocab, "w", encoding="utf-8") as f:
                json.dump(vocab_list, f, indent=2)

        # 3. Save local copy on SSD for instant querying
        print(f" -> Caching local copy:                 '{local_index}'...")
        faiss.write_index(self.index, local_index)
        with open(local_meta, "w", encoding="utf-8") as f:
            json.dump(self.id_to_metadata, f)
        if vinfo_map:
            with open(local_vinfo, "w", encoding="utf-8") as f:
                json.dump(vinfo_map, f, indent=2)
        if vocab_list:
            with open(local_vocab, "w", encoding="utf-8") as f:
                json.dump(vocab_list, f, indent=2)
            # Also save to current directory for tokenizer
            with open("detector_vocabulary.json", "w", encoding="utf-8") as f:
                json.dump(vocab_list, f, indent=2)

        print("\n🎉 Indexing Complete! Fresh FAISS index, metadata.json, and detector_vocabulary.json are saved.")


# ==========================================
# RUNTIME EXECUTION
# ==========================================
if __name__ == "__main__":
    indexer = FastAICDatasetIndexer(dimension=512)
    layout = get_dataset_layout()

    indexer.build_index(
        features_dir=layout.get("features_dir"),
        map_keyframes_dir=layout.get("map_keyframes_dir"),
        objects_dir=layout.get("objects_dir"),
        media_info_dir=layout.get("media_info_dir"),
        score_threshold=0.20
    )

    indexer.save()