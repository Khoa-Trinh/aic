import os
import io
import time
import json
import re
from PIL import Image

# Dual SDK support: prefer modern 'google-genai', fallback to 'google.generativeai'
try:
    from google import genai
    from google.genai import types
    USE_NEW_SDK = True
except ImportError:
    import google.generativeai as genai
    USE_NEW_SDK = False

DEFAULT_GENAI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_ID = "gemma-4-31b-it"


def image_to_jpeg_bytes(pil_img: Image.Image, max_size: int = 400, quality: int = 80) -> bytes:
    """Resizes and compresses image to lightweight JPEG bytes (~20KB) for instant single-shot API transfer."""
    img = pil_img.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class VLMReRanker:
    """
    Stage 3: Contrastive Listwise Multimodal Vision Re-ranker (Gemma 4 31B).
    Evaluates all candidate keyframes simultaneously using Chain-of-Thought (CoT)
    contrastive grounding with automated retry on 503 (high demand) and rate limits.
    """
    def __init__(self, api_key: str = None, model_name: str = MODEL_ID):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GENAI_API_KEY", DEFAULT_GENAI_API_KEY)
        self.model_name = model_name or MODEL_ID

        if USE_NEW_SDK:
            self.client = genai.Client(api_key=self.api_key)
            print(f"👁️ [VLM Re-ranker] Loaded Gemma 4 31B: '{self.model_name}' (google-genai SDK)")
        else:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
            print(f"👁️ [VLM Re-ranker] Loaded Gemma 4 31B: '{self.model_name}' (legacy SDK)")

    def rerank_candidates(
        self,
        query: str,
        structured_plan: dict,
        candidate_frames: list,
        top_n: int = 8,
        max_retries: int = 5
    ) -> list:
        """
        Contrastive Listwise Evaluation:
        Compares candidate frames in a single call with automated exponential backoff on 503 errors.
        """
        if not candidate_frames:
            return []

        valid_candidates = [c for c in candidate_frames[:top_n] if os.path.exists(c.get("frame_path", ""))]
        if not valid_candidates:
            print("   ℹ️ [VLM] No valid local images found on disk. Returning vector rank.")
            return candidate_frames

        print(f"\n👁️ [Stage 3] Contrastive Listwise VLM Re-ranking on {len(valid_candidates)} frames with Gemma 4 31B...")

        category = structured_plan.get("query_category", "General")
        action_queries = structured_plan.get("action_or_queries", ["main action or object event"])
        formation_queries = structured_plan.get("formation_or_queries", ["scene environment or layout"])
        attr_queries = structured_plan.get("attribute_queries", [])
        neg_rules = structured_plan.get("explicit_negative_rules", [])
        min_people = structured_plan.get("min_person_count", 0)

        criteria_lines = [
            f"• Query Category: {category}",
            f"• Main Action/Event: {', '.join(action_queries)}",
            f"• Scene/Layout Context: {', '.join(formation_queries)}"
        ]
        if attr_queries:
            criteria_lines.append(f"• Specific Attributes/Accessories/Colors: {', '.join(attr_queries)}")
        if min_people > 0:
            criteria_lines.append(f"• Minimum Person Count: At least {min_people} person(s)")

        rejection_block = ""
        if neg_rules:
            rejection_block = "EXPLICIT REJECTION RULES:\n" + "\n".join(f"- {rule}" for rule in neg_rules) + "\n"

        instruction = f"""You are an elite video retrieval visual judge for Known-Item Search (KIS).
User Query (Vietnamese): "{query}"

TARGET CRITERIA:
{chr(10).join(criteria_lines)}

{rejection_block}You are given {len(valid_candidates)} candidate keyframe images (labeled Image 1 to Image {len(valid_candidates)}).

STEP 1: CONTRASTIVE ANALYSIS (Chain-of-Thought)
Compare all {len(valid_candidates)} images side-by-side. Check which image best satisfies ALL target criteria and reject any image that violates the explicit rejection rules.

STEP 2: FINAL LISTWISE RANKING
Assign each image a calibrated match score from 0 to 100 based on the criteria.
Output strictly a JSON list of objects sorted from highest score to lowest:
[
  {{
    "image_index": 1,
    "score": 95,
    "visual_reason": "Clear explanation of why this image matches or violates the criteria."
  }}
]
"""
        contents = [instruction]
        for idx, cand in enumerate(valid_candidates, start=1):
            f_path = cand.get("frame_path", "")
            try:
                with Image.open(f_path) as raw_img:
                    img_bytes = image_to_jpeg_bytes(raw_img)
                    
                contents.append(f"\n--- Image {idx} (Keyframe #{cand.get('keyframe_num', 'N/A')}) ---")
                if USE_NEW_SDK:
                    contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
                else:
                    contents.append({"mime_type": "image/jpeg", "data": img_bytes})
            except Exception:
                pass

        for attempt in range(1, max_retries + 1):
            try:
                if USE_NEW_SDK:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=contents
                    )
                    raw_text = response.text.strip()
                else:
                    response = self.model.generate_content(contents)
                    raw_text = response.text.strip()

                if "```json" in raw_text:
                    raw_text = raw_text.split("```json")[1].split("```")[0].strip()
                elif "```" in raw_text:
                    raw_text = raw_text.split("```")[1].split("```")[0].strip()

                json_match = re.search(r"\[.*\]", raw_text, re.DOTALL)
                if json_match:
                    ratings = json.loads(json_match.group(0))
                else:
                    ratings = json.loads(raw_text)

                scored_list = []
                seen_indices = set()
                for item in ratings:
                    img_idx = item.get("image_index")
                    if img_idx and isinstance(img_idx, int) and 1 <= img_idx <= len(valid_candidates):
                        cand = valid_candidates[img_idx - 1].copy()
                        cand["vlm_score"] = float(item.get("score", 0))
                        cand["vlm_reason"] = item.get("visual_reason", "")
                        cand["final_score"] = cand["vlm_score"] / 100.0
                        scored_list.append(cand)
                        seen_indices.add(img_idx - 1)

                for i, cand in enumerate(valid_candidates):
                    if i not in seen_indices:
                        c_copy = cand.copy()
                        c_copy["vlm_score"] = float(cand.get("score", 0.0)) * 50.0
                        c_copy["vlm_reason"] = "Retained by vector retrieval score"
                        c_copy["final_score"] = cand.get("score", 0.0)
                        scored_list.append(c_copy)

                return sorted(scored_list, key=lambda x: x.get("vlm_score", 0), reverse=True)

            except Exception as e:
                err_str = str(e)
                if attempt < max_retries:
                    # Exponential backoff on 503 / 429 / UNAVAILABLE / high demand
                    wait_time = attempt * 2.0
                    print(f"   ⏳ [Server Busy / 503 UNAVAILABLE] Retrying Gemma 4 31B in {wait_time:.1f}s (Attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"   ⚠️ Gemma 4 31B VLM Error after {max_retries} attempts: {err_str}. Falling back to vector retrieval scores.")
                    return valid_candidates

        return valid_candidates
