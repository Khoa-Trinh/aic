import os
import sys
import csv
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from config import get_base_dir, get_output_dir


def format_timestamp(seconds: float) -> str:
    """Converts seconds (e.g. 125.4) to HH:MM:SS or MM:SS format (e.g. 02:05)."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def normalize_text(text: str) -> str:
    """Lowercases and normalizes Vietnamese diacritics for robust matching."""
    import unicodedata
    if not text:
        return ""
    text = str(text).lower()
    text = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in text if not unicodedata.combining(c))


def compute_media_info_boost(raw_query: str, title: str, author: str, keywords: list) -> float:
    """
    Computes an asymmetric score multiplier based on text overlap with video title/author/keywords.
    Awards +10% to +30% boost if thematic keywords match; 1.0x (zero penalty) if no match.
    """
    if not raw_query:
        return 1.0

    q_norm = normalize_text(raw_query)
    stopwords = {"canh", "quay", "mot", "hai", "ba", "bon", "nam", "nguoi", "trong", "nhom", "doan", "clip", "video", "co", "o", "la", "va", "voi", "de", "tap"}
    q_words = [w for w in q_norm.split() if len(w) > 2 and w not in stopwords]
    if not q_words:
        return 1.0

    target_text = normalize_text(f"{title} {author} {' '.join(keywords or [])}")
    if not target_text:
        return 1.0

    matched = sum(1 for w in q_words if w in target_text)
    if matched >= 3:
        return 1.30  # Strong match (+30%)
    elif matched == 2:
        return 1.20  # Moderate match (+20%)
    elif matched == 1 and len(q_words) <= 3:
        return 1.10  # Mild match (+10%)
    return 1.0


class VectorKISearchEngine:
    def __init__(self, base_dir: str = None):
        """
        Stage 1 & Stage 2 Retrieval Engine:
        - Multi-Query OR Max-Pooling (CLIP ViT-B/32)
        - Temporal Sequence Alignment (T-1 -> T0)
        - Instant Metadata Trash Cleaner (0ms)
        - Interactive Rocchio Relevance Feedback (Stage 0)
        """
        self.base_dir = base_dir or get_base_dir()
        print(f"📁 Vector Engine Base Dir: {self.base_dir}")
        self.map_keyframes_cache = {}
        
        # Check all possible locations for FAISS index and metadata
        candidates_to_check = [
            get_output_dir(),
            self.base_dir,
            get_base_dir(),
            "/kaggle/working",
            "/content/aic_data",
            "/content/drive/MyDrive/AICBaseline",
            "."
        ]

        faiss_path = None
        meta_path = None
        vinfo_path = None

        for p in candidates_to_check:
            if not p or not os.path.exists(p):
                continue
            if not faiss_path and os.path.exists(os.path.join(p, "vector_index.faiss")):
                faiss_path = os.path.join(p, "vector_index.faiss")
            if not meta_path and os.path.exists(os.path.join(p, "metadata.json")):
                meta_path = os.path.join(p, "metadata.json")
            if not vinfo_path and os.path.exists(os.path.join(p, "video_info_map.json")):
                vinfo_path = os.path.join(p, "video_info_map.json")

        if not faiss_path or not os.path.exists(faiss_path):
            print(f"❌ [CRITICAL ERROR]: FAISS index file 'vector_index.faiss' not found in any search path ({candidates_to_check})!")
            print("Run `python index.py` first to generate the index.")
            sys.exit(1)
        if not meta_path or not os.path.exists(meta_path):
            print(f"❌ [CRITICAL ERROR]: Metadata JSON file 'metadata.json' not found in any search path ({candidates_to_check})!")
            print("Run `python index.py` first to generate the metadata.")
            sys.exit(1)

        print(f"1. Loading FAISS index from '{faiss_path}'...")
        self.index = faiss.read_index(faiss_path)
        
        print(f"2. Loading metadata from '{meta_path}'...")
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = {int(k): v for k, v in json.load(f).items()}

        # Load video info map for media-info text boosting
        self.video_info_map = {}
        if vinfo_path and os.path.exists(vinfo_path):
            try:
                with open(vinfo_path, "r", encoding="utf-8") as f:
                    self.video_info_map = json.load(f)
            except Exception:
                pass

        # Build chronological video timelines for temporal neighbor expansion
        self.video_timelines = {}
        for idx, meta in self.metadata.items():
            vid = meta.get("video_id", "")
            if vid:
                if vid not in self.video_timelines:
                    self.video_timelines[vid] = []
                self.video_timelines[vid].append((float(meta.get("pts_time", 0.0)), idx))

        for vid in self.video_timelines:
            self.video_timelines[vid].sort(key=lambda x: x[0])
            
        self.map_keyframes_dir = find_component_path(["map-keyframes", "map_keyframes", "map"], required=False)
        self.keyframes_dir = find_component_path(["keyframes", "keyframe"], required=False)
        self.videos_dir = find_component_path(["videos", "video"], required=False)

        print(f"3. Loading English CLIP Model (openai/clip-vit-base-patch32)...")
        self.text_model = SentenceTransformer('openai/clip-vit-base-patch32')
        print(f"✅ Fast Vector Engine Ready ({self.index.ntotal:,} vectors, {len(self.video_timelines):,} videos)!\n")

    def _load_map_keyframes(self, vid: str):
        batch = vid.split('_')[0] if '_' in vid else ''
        possible_dirs = [
            self.map_keyframes_dir,
            os.path.join(self.base_dir, "map-keyframes"),
            "/kaggle/input/map-keyframes",
            "/content/AICBaseline/map-keyframes",
            "/content/drive/MyDrive/AICBaseline/map-keyframes",
        ]
        
        possible_files = []
        for m_dir in possible_dirs:
            if m_dir and os.path.exists(m_dir):
                possible_files.extend([
                    os.path.join(m_dir, f"{vid}.csv"),
                    os.path.join(m_dir, batch, f"{vid}.csv") if batch else "",
                    os.path.join(m_dir, f"{vid}.json"),
                ])

        for map_file in possible_files:
            if map_file and os.path.exists(map_file):
                try:
                    by_frame = {}
                    by_pts = {}
                    if map_file.endswith(".csv"):
                        with open(map_file, "r", encoding="utf-8-sig") as f:
                            reader = csv.DictReader(f)
                            field_map = {col.strip().lower(): col for col in reader.fieldnames or []}
                            n_col = field_map.get("n") or field_map.get("keyframe") or field_map.get("frame") or list(field_map.values())[0]
                            f_col = field_map.get("frame_idx") or field_map.get("frame") or field_map.get("raw_frame")
                            p_col = field_map.get("pts_time") or field_map.get("time") or field_map.get("timestamp")
                            
                            for row in reader:
                                n_val = row.get(n_col, '').strip()
                                if not n_val: continue
                                if f_col and f_col in row and row[f_col].strip():
                                    try: by_frame[int(float(row[f_col]))] = n_val
                                    except ValueError: pass
                                if p_col and p_col in row and row[p_col].strip():
                                    try: by_pts[float(row[p_col])] = n_val
                                    except ValueError: pass
                                        
                        return {"by_frame": by_frame, "by_pts": by_pts}
                    elif map_file.endswith(".json"):
                        with open(map_file, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                for item in data:
                                    n_val = str(item.get("n", item.get("keyframe", "")))
                                    if "frame_idx" in item: by_frame[int(item["frame_idx"])] = n_val
                                    if "pts_time" in item: by_pts[float(item["pts_time"])] = n_val
                            return {"by_frame": by_frame, "by_pts": by_pts}
                except Exception:
                    pass
        return None

    def _resolve_video_path(self, vid: str) -> str:
        batch = vid.split('_')[0] if '_' in vid else ''
        candidate_bases = [self.videos_dir, os.path.join(self.base_dir, "videos"), self.base_dir, "/content/AICBaseline", "/content/drive/MyDrive/AICBaseline"]

        for b_dir in candidate_bases:
            if not b_dir or not os.path.exists(b_dir): continue
            if batch:
                p_mp4 = os.path.join(b_dir, batch, f"{vid}.mp4").replace("\\", "/")
                if os.path.exists(p_mp4): return p_mp4
                p_webm = os.path.join(b_dir, batch, f"{vid}.webm").replace("\\", "/")
                if os.path.exists(p_webm): return p_webm
            p_flat = os.path.join(b_dir, f"{vid}.mp4").replace("\\", "/")
            if os.path.exists(p_flat): return p_flat

        if batch:
            return f"/content/drive/MyDrive/AICBaseline/videos/{batch}/{vid}.mp4"
        return f"/content/drive/MyDrive/AICBaseline/videos/{vid}.mp4"

    def _resolve_frame_path(self, vid: str, frame_idx, pts_time: float):
        batch = vid.split('_')[0] if '_' in vid else ''
        keyframe_n = None
        if vid not in self.map_keyframes_cache:
            self.map_keyframes_cache[vid] = self._load_map_keyframes(vid)
            
        mapping = self.map_keyframes_cache[vid]
        if mapping:
            try:
                f_int = int(float(frame_idx))
                if f_int in mapping.get("by_frame", {}):
                    keyframe_n = mapping["by_frame"][f_int]
            except (ValueError, TypeError): pass
                
            if not keyframe_n and mapping.get("by_pts"):
                closest_pts = min(mapping["by_pts"].keys(), key=lambda p: abs(p - pts_time))
                keyframe_n = mapping["by_pts"][closest_pts]

        candidate_bases = [self.keyframes_dir, os.path.join(self.base_dir, "keyframes"), "/content/AICBaseline", self.base_dir, "/content/drive/MyDrive/AICBaseline"]
        keyframe_dirs = []
        for b_dir in candidate_bases:
            if b_dir and os.path.exists(b_dir):
                keyframe_dirs.append(os.path.join(b_dir, vid).replace("\\", "/"))
                keyframe_dirs.append(os.path.join(b_dir, "keyframes", vid).replace("\\", "/"))
                if batch:
                    keyframe_dirs.append(os.path.join(b_dir, batch, vid).replace("\\", "/"))
                    keyframe_dirs.append(os.path.join(b_dir, "keyframes", batch, vid).replace("\\", "/"))

        for k_dir in keyframe_dirs:
            if os.path.exists(k_dir):
                files = os.listdir(k_dir)
                image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if image_files:
                    if keyframe_n is not None:
                        try:
                            n_int = int(float(keyframe_n))
                            for img_f in image_files:
                                base_name = os.path.splitext(img_f)[0]
                                try:
                                    if int(base_name) == n_int:
                                        return f"{k_dir}/{img_f}", base_name
                                except ValueError:
                                    if base_name == str(keyframe_n):
                                        return f"{k_dir}/{img_f}", base_name
                        except ValueError: pass

        target_val = keyframe_n if keyframe_n is not None else frame_idx
        try:
            t_int = int(float(target_val))
            pad = f"{t_int:03d}" if t_int < 1000 else str(t_int)
        except ValueError:
            pad = str(target_val)

        if self.keyframes_dir and os.path.exists(os.path.join(self.keyframes_dir, vid)):
            return f"{self.keyframes_dir}/{vid}/{pad}.jpg", pad
        return f"{self.base_dir}/keyframes/{vid}/{pad}.jpg", pad

    def encode_queries(self, queries: list):
        valid_queries = [q.strip() for q in queries if q and isinstance(q, str) and q.strip()]
        if not valid_queries:
            valid_queries = ["video keyframe"]
        embeddings = self.text_model.encode(valid_queries).astype("float32")
        faiss.normalize_L2(embeddings)
        return embeddings

    def apply_rocchio_feedback(
        self,
        base_query_vec: np.ndarray,
        pos_indices: list = None,
        neg_indices: list = None,
        alpha: float = 1.0,
        beta: float = 0.75,
        gamma: float = 0.50
    ) -> np.ndarray:
        """
        Stage 0: Instant 0ms Rocchio Relevance Feedback.
        Q_new = alpha * Q_base + beta * Mean(Pos_Vectors) - gamma * Mean(Neg_Vectors)
        """
        steered_vec = alpha * base_query_vec.copy()

        if pos_indices:
            pos_matrix = np.array([self.index.reconstruct(int(i)) for i in pos_indices if int(i) in self.metadata], dtype="float32")
            if len(pos_matrix) > 0:
                pos_mean = np.mean(pos_matrix, axis=0, keepdims=True)
                steered_vec += beta * pos_mean

        if neg_indices:
            neg_matrix = np.array([self.index.reconstruct(int(i)) for i in neg_indices if int(i) in self.metadata], dtype="float32")
            if len(neg_matrix) > 0:
                neg_mean = np.mean(neg_matrix, axis=0, keepdims=True)
                steered_vec -= gamma * neg_mean

        faiss.normalize_L2(steered_vec)
        return steered_vec

    def retrieve_clean_candidates(
        self,
        shot_plan: dict,
        top_k: int = 8,
        pos_feedback_ids: list = None,
        neg_feedback_ids: list = None,
        raw_query: str = ""
    ):
        action_queries = shot_plan.get("action_or_queries") or []
        formation_queries = shot_plan.get("formation_or_queries") or []
        attr_queries = shot_plan.get("attribute_queries") or []
        temp_seq = shot_plan.get("temporal_sequence") or {}
        min_people = shot_plan.get("min_person_count", 1)

        if isinstance(action_queries, str): action_queries = [action_queries]
        if isinstance(formation_queries, str): formation_queries = [formation_queries]
        if isinstance(attr_queries, str): attr_queries = [attr_queries]

        t_minus_1 = temp_seq.get("t_minus_1", "") if isinstance(temp_seq, dict) else ""
        t_0 = temp_seq.get("t_0", "") if isinstance(temp_seq, dict) else ""

        # Group logically for Sliced Pooling
        action_list = action_queries.copy()
        if t_0 and t_0 not in action_list: action_list.append(t_0)

        form_list = formation_queries.copy()
        if t_minus_1 and t_minus_1 not in form_list: form_list.append(t_minus_1)

        attr_list = attr_queries.copy()

        if not action_list:
            action_list = ["video keyframe"]

        # 1. Encode ONLY clean, independent queries (No 77-token Frankenstein string)
        all_queries = action_list + form_list + attr_list
        if not all_queries:
            all_queries = ["video keyframe"]
            action_list = all_queries

        query_matrix = self.encode_queries(all_queries)

        # Apply Rocchio Steering to the primary action vector
        if pos_feedback_ids or neg_feedback_ids:
            primary_steered = self.apply_rocchio_feedback(
                query_matrix[0:1],
                pos_indices=pos_feedback_ids,
                neg_indices=neg_feedback_ids
            )
            query_matrix[0] = primary_steered[0]

        # 2. Search FAISS for each query branch to cast a wide net (1500 candidates per branch)
        candidate_ids = set()
        for q_vec in query_matrix:
            _, idxs = self.index.search(q_vec.reshape(1, -1), 1500)
            for idx in idxs[0]:
                if int(idx) in self.metadata:
                    candidate_ids.add(int(idx))

        # =========================================================
        # 🚨 THE METADATA BYPASS (Zero-Shot Rescue V2)
        # =========================================================
        req_objects = shot_plan.get("required_objects", [])
        person_synonyms = {"person", "man", "woman", "human body", "human face", "boy", "girl"}
        
        # 1. Filter out generic tags so we only hunt for rare accessories
        rare_objects = [req for req in req_objects if req.lower() not in person_synonyms]
        
        if len(rare_objects) > 0:
            print(f"🚨 STRICT BYPASS: Hunting exclusively for ALL rare objects: {rare_objects}")
            injected_count = 0
            for idx_key, meta in self.metadata.items():
                c_counts = meta.get("object_counts", {})
                
                rare_match = sum(1 for req in rare_objects if any(req.lower() in k.lower() for k in c_counts.keys()))
                
                # STRICT: Only force-inject if it contains EVERY rare object
                if rare_match == len(rare_objects):
                    if int(idx_key) not in candidate_ids:
                        candidate_ids.add(int(idx_key))
                        injected_count += 1
            if injected_count > 0:
                print(f"🚨 [Metadata Bypass] Force-injected {injected_count} exact rare-match frames into evaluation net!")

        cand_list = list(candidate_ids)
        if not cand_list:
            return []

        # 3. Retrieve embeddings & Compute Clean Sliced Max-Pooling
        cand_matrix = np.zeros((len(cand_list), 512), dtype="float32")
        for i, idx in enumerate(cand_list):
            cand_matrix[i] = self.index.reconstruct(int(idx))

        sim_matrix = np.dot(cand_matrix, query_matrix.T)

        idx_act = len(action_list)
        idx_form = idx_act + len(form_list)
        
        sim_action = np.max(sim_matrix[:, :idx_act], axis=1) if len(action_list) > 0 else np.zeros(len(cand_list))
        sim_form = np.max(sim_matrix[:, idx_act:idx_form], axis=1) if len(form_list) > 0 else np.zeros(len(cand_list))
        sim_attr = np.max(sim_matrix[:, idx_form:], axis=1) if len(attr_list) > 0 else np.zeros(len(cand_list))

        w_act, w_form, w_attr = 0.50, 0.25, 0.25
        fused_scores = (sim_action * w_act) + (sim_form * w_form) + (sim_attr * w_attr)

        # =========================================================
        # =========================================================
        # 🔍 1. DUAL TARGET EXTRACTION & SCORING (#095 and #059)
        # =========================================================
        TARGET_VID = "L30_V046"
        DEBUG_FRAMES = ["095", "059"]
        target_debug_data = {}

        rare_objects = [req for req in req_objects if req.lower() not in person_synonyms]

        for idx_key, meta in self.metadata.items():
            if meta.get("video_id") == TARGET_VID:
                _, k_num = self._resolve_frame_path(TARGET_VID, meta.get('frame_idx', idx_key), float(meta.get('pts_time', 0.0)))
                k_str = str(k_num).zfill(3) if str(k_num).isdigit() else str(k_num)
                
                for target_kf in DEBUG_FRAMES:
                    if target_kf in k_str:
                        t_vec = self.index.reconstruct(int(idx_key)).reshape(1, -1)
                        t_sim = np.dot(t_vec, query_matrix.T)[0]
                        
                        t_act = float(np.max(t_sim[:idx_act])) if idx_act > 0 else 0.0
                        t_form = float(np.max(t_sim[idx_act:idx_form])) if len(form_list) > 0 else 0.0
                        t_attr = float(np.max(t_sim[idx_form:])) if len(attr_list) > 0 else 0.0
                        t_base = (t_act * w_act) + (t_form * w_form) + (t_attr * w_attr)
                        
                        t_counts = meta.get("object_counts", {})
                        rare_match = sum(1 for req in rare_objects if any(req.lower() in k.lower() for k in t_counts.keys()))
                        
                        t_final = t_base
                        if len(rare_objects) > 0 and rare_match == len(rare_objects):
                            t_final *= 1.50
                        elif rare_match > 0:
                            t_final *= (1.0 + (rare_match * 0.05))
                            
                        t_people = sum(t_counts.get(syn, 0) for syn in person_synonyms)
                        if min_people >= 4:
                            if t_people <= 1:
                                t_final *= 0.60
                            elif t_people >= 4:
                                t_final *= 1.10
                                
                        target_debug_data[target_kf] = {
                            "video_id": TARGET_VID,
                            "keyframe": str(k_num),
                            "idx": idx_key,
                            "raw_act": t_act,
                            "raw_form": t_form,
                            "raw_attr": t_attr,
                            "base_fused": t_base,
                            "all_objs": list(t_counts.keys()),
                            "rare_matched": rare_match,
                            "people_count": t_people,
                            "final_score": t_final,
                            "in_cand_pool": int(idx_key) in candidate_ids
                        }

        # =========================================================
        # ⚙️ 2. SCORING & VIDEO-LEVEL DEDUPLICATION
        # =========================================================
        video_leaderboard = {}
        candidate_metadata_cache = {}

        for i, idx in enumerate(cand_list):
            meta = self.metadata[idx].copy()
            vid = meta.get("video_id", "")
            if not vid:
                continue

            score = float(fused_scores[i])
            c_counts = meta.get("object_counts", {})

            rare_match = sum(1 for req in rare_objects if any(req.lower() in k.lower() for k in c_counts.keys()))
            if len(rare_objects) > 0 and rare_match == len(rare_objects):
                score *= 1.50
            elif rare_match > 0:
                score *= (1.0 + (rare_match * 0.05))

            total_people = sum(c_counts.get(syn, 0) for syn in person_synonyms)
            if min_people >= 4:
                if total_people <= 1:
                    score *= 0.60
                elif total_people >= 4:
                    score *= 1.10

            # Spatial Geometry & Lineup Layout Boosting (Bounding Boxes)
            spatial_info = meta.get("spatial_info", {})
            if spatial_info.get("people_in_row") and (min_people >= 4 or any("row" in f or "line" in f for f in formation_queries)):
                score *= 1.15  # Verified horizontal lineup of people (+15%)

            # Asymmetric Media-Info Text Boost (title, author, keywords)
            v_info = self.video_info_map.get(vid, {})
            v_title = v_info.get("title") or meta.get("title", "")
            v_author = v_info.get("author") or meta.get("author", "")
            v_keys = v_info.get("keywords") or []
            media_boost = compute_media_info_boost(raw_query, v_title, v_author, v_keys)
            if media_boost > 1.0:
                score *= media_boost

            meta['score'] = score
            meta['index_id'] = idx
            meta['debug_act'] = float(sim_action[i])
            meta['debug_form'] = float(sim_form[i])
            meta['debug_attr'] = float(sim_attr[i])
            meta['debug_base'] = float(fused_scores[i])
            meta['debug_all_objs'] = list(c_counts.keys())
            meta['debug_people'] = total_people

            candidate_metadata_cache[idx] = meta

            # Track the single highest scoring keyframe per video
            if vid not in video_leaderboard or score > video_leaderboard[vid]['score']:
                video_leaderboard[vid] = meta

        # Sort distinct videos by top score (prevents 1 video from taking multiple top-5 slots)
        top_distinct_videos = sorted(video_leaderboard.values(), key=lambda x: x['score'], reverse=True)

        # =========================================================
        # 📊 3. DETAILED COMPARISON DISPLAY
        # =========================================================
        print("\n" + "=" * 80)
        print("🔍 DETAILED SCORE BREAKDOWN: TARGETS (#095 & #059) vs TOP 5 DISTINCT VIDEOS")
        print("=" * 80)

        for target_kf in DEBUG_FRAMES:
            info = target_debug_data.get(target_kf)
            if info:
                in_pool_flag = "✅ YES" if info['in_cand_pool'] else "❌ NO (Cut by FAISS)"
                print(f"🎯 [TARGET FRAME #{info['keyframe']}] -> {info['video_id']} (Index {info['idx']})")
                print(f"   In Candidate Pool? : {in_pool_flag}")
                print(f"   Raw Vector Scores  : Act: {info['raw_act']:.4f} | Form: {info['raw_form']:.4f} | Attr: {info['raw_attr']:.4f}")
                print(f"   Base Fused Score   : {info['base_fused']:.4f}")
                print(f"   Rare Objs Matched  : {info['rare_matched']} / {len(rare_objects)} {rare_objects}")
                print(f"   Detected Objects   : {info['all_objs']}")
                print(f"   FINAL SCORE        : {info['final_score']:.4f}")
                
                target_meta = self.metadata[info['idx']]
                t_raw_idx = target_meta.get('frame_idx', info['idx'])
                t_pts = float(target_meta.get('pts_time', 0.0))
                t_path, _ = self._resolve_frame_path(info['video_id'], t_raw_idx, t_pts)
                print(f"   🖼️ Frame Path      : {t_path}")
                try:
                    from IPython.display import display, Image as IPImage
                    if os.path.exists(t_path):
                        display(IPImage(filename=t_path, width=340))
                except Exception:
                    pass
                print()
            else:
                print(f"❌ [TARGET FRAME #{target_kf}] Could not be resolved in metadata.\n")

        print("-" * 80)
        print("🏆 TOP 5 DISTINCT VIDEO SCENES (1 Frame Per Video):")
        print("-" * 80)

        for rank, cand in enumerate(top_distinct_videos[:5], start=1):
            vid = cand.get('video_id', '')
            _, k_num = self._resolve_frame_path(vid, cand.get('frame_idx', cand['index_id']), float(cand.get('pts_time', 0.0)))
            c_path = cand.get('frame_path', '')
            print(f"Rank {rank} | Video: {vid} / Keyframe #{k_num} (Index {cand['index_id']})")
            print(f"  • Raw Vector Scores : Act: {cand['debug_act']:.4f} | Form: {cand['debug_form']:.4f} | Attr: {cand['debug_attr']:.4f}")
            print(f"  • Base Fused Score  : {cand['debug_base']:.4f}")
            print(f"  • Detected Objects  : {cand['debug_all_objs']}")
            print(f"  • FINAL SCORE       : {cand['score']:.4f}")
            if c_path:
                print(f"  • Frame Path        : {c_path}")
                try:
                    from IPython.display import display, Image as IPImage
                    if os.path.exists(c_path):
                        display(IPImage(filename=c_path, width=340))
                except Exception:
                    pass
            print()

        print("=" * 80 + "\n")

        # =========================================================
        # 5. SCENE-LEVEL TEMPORAL AGGREGATION (+/- 80 frames)
        # =========================================================
        expanded_candidate_ids = set()
        
        # INCREASED FROM [:5] to [:15] to safely capture high-scoring scenes
        for cand in top_distinct_videos[:15]:
            vid = cand['video_id']
            best_idx = cand['index_id']
            expanded_candidate_ids.add(best_idx)
            
            if vid in self.video_timelines:
                timeline = self.video_timelines[vid]
                curr_pos = next((p for p, item in enumerate(timeline) if item[1] == best_idx), None)
                
                if curr_pos is not None:
                    # Expanded to 80 to ensure we bridge long gaps in dense videos
                    start_pos = max(0, curr_pos - 80)
                    end_pos = min(len(timeline), curr_pos + 81)
                    for p in range(start_pos, end_pos):
                        expanded_candidate_ids.add(timeline[p][1])

        print(f"🎬 Top {len(top_distinct_videos[:15])} Video Scenes Selected for Coattail Expansion...")

        # =========================================================
        # 6. STAGE 2B: ACTION-DRIVEN INTRA-VIDEO RERANKING
        # =========================================================
        expanded_list = list(expanded_candidate_ids)
        expanded_matrix = np.zeros((len(expanded_list), 512), dtype="float32")
        for i, idx in enumerate(expanded_list):
            expanded_matrix[i] = self.index.reconstruct(int(idx))

        expanded_sim_matrix = np.dot(expanded_matrix, query_matrix.T)
        
        e_sim_act = np.max(expanded_sim_matrix[:, :idx_act], axis=1) if idx_act > 0 else np.zeros(len(expanded_list))
        e_sim_form = np.max(expanded_sim_matrix[:, idx_act:idx_form], axis=1) if len(form_list) > 0 else np.zeros(len(expanded_list))
        e_sim_attr = np.max(expanded_sim_matrix[:, idx_form:], axis=1) if len(attr_list) > 0 else np.zeros(len(expanded_list))
        
        # AGGRESSIVE WEIGHT SHIFT: Action is now 70%, Form 20%, Attr 10%
        w_act_intra, w_form_intra, w_attr_intra = 0.70, 0.20, 0.10
        intra_scores = (e_sim_act * w_act_intra) + (e_sim_form * w_form_intra) + (e_sim_attr * w_attr_intra)

        clean_results = []
        for i, idx in enumerate(expanded_list):
            meta = self.metadata[idx].copy()
            score = float(intra_scores[i])
            
            vid = meta.get('video_id', '')
            raw_frame_idx = meta.get('frame_idx', idx)
            pts_time = float(meta.get('pts_time', 0.0))
            f_path, k_num = self._resolve_frame_path(vid, raw_frame_idx, pts_time)
            
            meta['score'] = score
            meta['index_id'] = idx
            meta['frame_path'] = f_path
            meta['keyframe_num'] = k_num
            meta['video_path'] = self._resolve_video_path(vid)
            meta['time_formatted'] = format_timestamp(pts_time)
            meta['watch_url_timestamped'] = f"{meta.get('watch_url', '')}&t={int(pts_time)}s" if meta.get('watch_url') else ""
            meta['debug_e_act'] = float(e_sim_act[i])
            
            clean_results.append(meta)

        clean_sorted = sorted(clean_results, key=lambda x: x['score'], reverse=True)

        # =========================================================
        # 🔍 NEW DEBUG: STAGE 2B INTRA-VIDEO LEADERBOARD FOR TARGET
        # =========================================================
        TARGET_VID = "L30_V046"
        print("\n" + "=" * 80)
        print(f"🔍 STAGE 2B EXPANSION LEADERBOARD FOR {TARGET_VID}")
        print("=" * 80)
        
        target_vid_frames = [c for c in clean_sorted if c['video_id'] == TARGET_VID]
        if not target_vid_frames:
            print(f"❌ {TARGET_VID} had ZERO frames in the expansion pool!")
        else:
            print(f"Found {len(target_vid_frames)} total frames for {TARGET_VID} in the expansion pool.")
            print("Top 5 fighting for the VLM slots:")
            for rank, c in enumerate(target_vid_frames[:5], start=1):
                marker = "🎯 [TARGET #095]" if "095" in str(c['keyframe_num']) else ""
                print(f"  {rank}. Keyframe #{c['keyframe_num']} | Stage 2B Score: {c['score']:.4f} (Act: {c['debug_e_act']:.4f}) {marker}")
            
            # Check if 095 is further down
            found_95 = next(( (i+1, c) for i, c in enumerate(target_vid_frames) if "095" in str(c['keyframe_num'])), None)
            if found_95 and found_95[0] > 5:
                print(f"  ... ⚠️ [TARGET #095] is buried at Rank {found_95[0]} with Score {found_95[1]['score']:.4f}")
        print("=" * 80 + "\n")

        # =========================================================
        # 7. DEDUPLICATE AND FUNNEL TO STAGE 3 VLM
        # =========================================================
        final_top_k = []
        video_counts = {}
        for cand in clean_sorted:
            vid = cand['video_id']
            # Increased allowance to 3 frames per video to prevent dropping #095
            if video_counts.get(vid, 0) < 3:  
                final_top_k.append(cand)
                video_counts[vid] = video_counts.get(vid, 0) + 1
            if len(final_top_k) >= top_k:
                break
                
        return final_top_k

    def execute_search_plan(
        self,
        structured_json: dict,
        top_k: int = 8,
        pos_feedback_ids: list = None,
        neg_feedback_ids: list = None,
        raw_query: str = ""
    ):
        print(f"🚀 [Stage 2] Fast Multi-Query OR Retrieval & Trash Cleaning (Output: {top_k} frames)...")
        return self.retrieve_clean_candidates(
            structured_json,
            top_k=top_k,
            pos_feedback_ids=pos_feedback_ids,
            neg_feedback_ids=neg_feedback_ids,
            raw_query=raw_query
        )
