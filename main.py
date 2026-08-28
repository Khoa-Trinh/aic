import os
import sys
import json
import argparse

# Inline image display for Google Colab / Jupyter notebooks
try:
    from IPython.display import display, Image as IPImage
    HAS_IPYTHON = True
except ImportError:
    HAS_IPYTHON = False

# Ensure current folder is in sys.path
try:
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    CURRENT_DIR = os.getcwd()

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# Import modules
from config import get_base_dir
from tokenizer import VideoQueryTokenizer
from vector_search import VectorKISearchEngine, format_timestamp
from vlm_reranker import VLMReRanker


def display_frame_preview(f_path: str, width: int = 340):
    """Renders the image preview directly inside Google Colab / Kaggle notebook cells."""
    if HAS_IPYTHON:
        if os.path.exists(f_path):
            display(IPImage(filename=f_path, width=width))
        else:
            print(f"      ℹ️ [Image not found at: {f_path}]")


class EndToEndKISSystem:
    """
    SOTA 4-Stage Multimodal Known-Item Search Engine:
    Stage 0: Interactive Rocchio Relevance Feedback (0ms Latent Space Steering)
    Stage 1: LLM Query & Temporal Event Deconstruction (Gemma 4 31B)
    Stage 2: Multi-Query OR Retrieval + Metadata Trash Cleaner (CLIP + FAISS)
    Stage 3: Contrastive Listwise VLM Reasoning (Gemma 4 31B Multimodal)
    """
    def __init__(
        self,
        base_dir: str = None,
        api_key: str = None,
        model_name: str = "gemma-4-31b-it",
        enable_vlm: bool = True
    ):
        self.base_dir = base_dir or get_base_dir()
        print("🔧 Initializing SOTA Multimodal KIS System...")
        print(f" -> Base Data Directory: {self.base_dir}")
        self.enable_vlm = enable_vlm
        self.tokenizer = VideoQueryTokenizer(
            api_key=api_key,
            model_name=model_name,
            vocab_path=os.path.join(base_dir, "detector_vocabulary.json")
        )
        self.search_engine = VectorKISearchEngine(base_dir=base_dir)
        
        if self.enable_vlm:
            self.vlm_reranker = VLMReRanker(api_key=api_key, model_name=model_name)
            print("👁️ [Stage 3 VLM] ENABLED (Gemma 4 31B Multimodal Re-ranker Active)")
        else:
            self.vlm_reranker = None
            print("⚡ [VLM Re-ranker] DISABLED (Running pure fast Vector Engine mode)")
            
        print("🚀 System Ready for Queries!\n")

    def process_query(
        self,
        query: str,
        pos_feedback_ids: list = None,
        neg_feedback_ids: list = None
    ) -> list:
        """
        Processes a natural language query end-to-end with optional Rocchio feedback.
        """
        print("\n" + "=" * 65)
        print(f"📥 Input Query: {query}")
        if pos_feedback_ids or neg_feedback_ids:
            print(f"🎯 [Stage 0] Applying Rocchio Steering (Positives: {len(pos_feedback_ids or [])}, Negatives: {len(neg_feedback_ids or [])})...")

        print("⚙️ [Stage 1] Expanding and decomposing query with Gemma 4 31B...")
        structured_plan = self.tokenizer.tokenize_query(query)
        
        print("\n📋 [Generated Search Plan]:")
        print(json.dumps(structured_plan, indent=2, ensure_ascii=False))
        
        # Stage 2 & 2B: Fast Multi-Query OR Retrieval + Coattail Aggregation + Intra-Video Action Reranking (Top 8)
        candidates = self.search_engine.execute_search_plan(
            structured_plan,
            top_k=8,
            pos_feedback_ids=pos_feedback_ids,
            neg_feedback_ids=neg_feedback_ids,
            raw_query=query
        )
        
        # Stage 3: Contrastive Listwise VLM Re-ranking (Top 8)
        if self.enable_vlm and self.vlm_reranker and candidates:
            final_results = self.vlm_reranker.rerank_candidates(query, structured_plan, candidates, top_n=8)
            return final_results
        return candidates


# ==========================================
# INTERACTIVE TERMINAL LOOP WITH ROCCHIO
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End Multimodal KIS Search Terminal")
    parser.add_argument(
        "--base_dir",
        type=str,
        default=os.environ.get("AIC_BASE_DIR", "/content/aic_data"),
        help="Path to folder containing vector_index.faiss, metadata.json, keyframes/, and videos/"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Google Gemini API Key (optional)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="gemma-4-31b-it",
        help="LLM model name (default: gemma-4-31b-it)"
    )
    parser.add_argument(
        "--no_vlm",
        action="store_true",
        help="Disable Gemma 4 31B multimodal re-ranking (run pure vector retrieval mode)"
    )
    args, _ = parser.parse_known_args()

    use_vlm = not args.no_vlm

    # Initialize System
    kis_system = EndToEndKISSystem(
        base_dir=args.base_dir,
        api_key=args.api_key,
        model_name=args.model_name,
        enable_vlm=use_vlm
    )

    print("=" * 65)
    print(" 🚀 SOTA MULTIMODAL KIS SEARCH TERMINAL")
    print(" • Enter query to search.")
    print(" • Type '-2' to reject Rank 2 image (Instant Rocchio feedback).")
    print(" • Type '+1' to reinforce Rank 1 image.")
    print(" • Type 'q' or 'exit' to quit.")
    print("=" * 65)

    last_query = ""
    last_results = []
    pos_ids = []
    neg_ids = []

    while True:
        print("\n" + "-" * 65)
        user_input = input("Enter query or feedback (+1 / -2): ").strip()

        if user_input.lower() in ["q", "quit", "exit"]:
            print("Exiting search terminal.")
            break

        if not user_input:
            continue

        # Check for Rocchio feedback commands (e.g. -2, +1, neg:2, pos:1)
        if (user_input.startswith("-") or user_input.startswith("+") or user_input.startswith("neg:") or user_input.startswith("pos:")) and last_results:
            try:
                sign = user_input[0]
                rank_str = user_input[1:] if sign in ["+", "-"] else user_input.split(":")[1]
                rank_num = int(rank_str)
                
                if 1 <= rank_num <= len(last_results):
                    target_cand = last_results[rank_num - 1]
                    cand_id = target_cand["index_id"]
                    
                    if sign == "-" or user_input.startswith("neg:"):
                        neg_ids.append(cand_id)
                        print(f"🚫 Flagged Rank {rank_num} (Keyframe #{target_cand.get('keyframe_num')}) as NEGATIVE distractor.")
                    else:
                        pos_ids.append(cand_id)
                        print(f"⭐ Flagged Rank {rank_num} (Keyframe #{target_cand.get('keyframe_num')}) as POSITIVE target.")
                        
                    # Re-fire with steered latent space
                    results = kis_system.process_query(last_query, pos_feedback_ids=pos_ids, neg_feedback_ids=neg_ids)
                    last_results = results
                else:
                    print(f"Invalid rank number {rank_num}. Must be 1 to {len(last_results)}.")
                    continue
            except Exception as e:
                print(f"Feedback error: {e}. Please enter regular query.")
                continue
        else:
            # New Query
            last_query = user_input
            pos_ids = []
            neg_ids = []
            results = kis_system.process_query(user_input)
            last_results = results

        print("\n🏆 TOP SEARCH RESULTS (CONTRASTIVE VLM-VERIFIED):")
        if not results:
            print("No matching frames found.")
            continue

        for i, res in enumerate(results[:5], 1):
            vid = res['video_id']
            pts = float(res.get('pts_time', 0))
            pts_fmt = res.get('time_formatted', format_timestamp(pts))
            k_num = res.get('keyframe_num', 'N/A')
            raw_frame = res.get('raw_frame_idx', res.get('frame_idx', 'N/A'))
            f_path = res.get('frame_path', f"{args.base_dir}/keyframes/{vid}/{k_num}.jpg")
            v_path = res.get('video_path', f"{args.base_dir}/videos/{vid.split('_')[0]}/{vid}.mp4")
            f_name = os.path.basename(f_path)
            watch_url = res.get('watch_url_timestamped') or (f"{res.get('watch_url', '')}&t={int(pts)}s" if res.get('watch_url') else "N/A")
            
            vlm_score = res.get("vlm_score", res.get("score", 0.0))
            vlm_reason = res.get("vlm_reason", "")
            
            print(f"\n🎬 Rank {i} | Video: {vid} | Match Score: {vlm_score:.1f}/100")
            if vlm_reason:
                print(f"   💡 Contrastive Grounding: \"{vlm_reason}\"")
            print(f"   ⏱️ Timestamp:    {pts_fmt} ({pts:.2f}s)  <-- Scrub to {pts_fmt} in video player")
            print(f"   🎞️ Keyframe:     #{k_num} ({f_name}) [Raw Frame: {raw_frame}]")
            print(f"   🖼️ Frame Path:   {f_path}")
            print(f"   📂 Video Path:   {v_path}")
            print(f"   🌐 YouTube Link: {watch_url}  <-- Jumps to {pts_fmt}")
            display_frame_preview(f_path, width=340)