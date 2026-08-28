import os
import json
import re

# Dual SDK support: prefer modern 'google-genai', fallback to 'google.generativeai'
try:
    from google import genai
    USE_NEW_SDK = True
except ImportError:
    import google.generativeai as genai
    USE_NEW_SDK = False

from config import get_base_dir, get_output_dir

DEFAULT_GENAI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_ID = "gemma-4-31b-it"


class VideoQueryTokenizer:
    """
    Tokenizer & Query Deconstruction Engine powered by Gemma 4 31B (gemma-4-31b-it).
    Extracts multi-aspect OR-queries, temporal event sequences (T-1, T0, T+1), and explicit negative rejection rules.
    """
    def __init__(self, api_key: str = None, model_name: str = MODEL_ID, vocab_path: str = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GENAI_API_KEY") or DEFAULT_GENAI_API_KEY
        self.model_name = model_name or MODEL_ID

        # Try loading pre-extracted detector vocabulary across Kaggle, Colab, local
        self.detector_vocab = []
        possible_vocab_paths = [
            vocab_path,
            os.path.join(get_output_dir(), "detector_vocabulary.json"),
            os.path.join(get_base_dir(), "detector_vocabulary.json"),
            "detector_vocabulary.json",
            "/kaggle/working/detector_vocabulary.json",
            "/content/aic_data/detector_vocabulary.json",
            "/content/drive/MyDrive/AICBaseline/detector_vocabulary.json"
        ]
        for p in possible_vocab_paths:
            if p and os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        self.detector_vocab = json.load(f)
                    print(f"📚 [Tokenizer] Loaded {len(self.detector_vocab)} canonical detector vocabulary classes from '{p}'")
                    break
                except Exception:
                    pass

        if USE_NEW_SDK:
            self.client = genai.Client(api_key=self.api_key)
            print(f"🤖 [Tokenizer] Loaded Gemma 4 31B: '{self.model_name}' (google-genai SDK)")
        else:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
            print(f"🤖 [Tokenizer] Loaded Gemma 4 31B: '{self.model_name}' (legacy SDK)")
        
        self.system_prompt = """
You are an expert multilingual video retrieval query deconstruction engine for Known-Item Search (KIS).
Your task is to translate and deconstruct Vietnamese queries into a structured search plan for CLIP/Multimodal VLMs.

CRITICAL RULES:
- ZERO ASSUMPTIONS: Do not hallucinate unstated physical postures, camera angles, or environments. If a posture is not explicitly stated, use agnostic terms or provide multiple variations (e.g., both sitting and standing).
- POSTURE DUALISM MANDATE: Whenever a human action involving reaching, bending, stretching, or working is described without an explicit posture, you MUST include:
  1. At least one SEATED/GROUND variation (e.g., 'people sitting on the ground stretching forward touching toes', 'seated hamstring stretch on the floor', 'people sitting on the ground reaching for toes').
  2. At least one STANDING/UPRIGHT variation (e.g., 'people standing and bending forward to touch toes').
- DYNAMIC ADAPTATION: Adapt your output based on the "query_category". For cooking queries, "formation" means plate layout. For multi-scene queries (e.g., map changing to a dam), map the scene changes directly to the "temporal_sequence".
- DETECTOR VOCABULARY ALIGNMENT: For "required_objects", ALWAYS use canonical OpenImages/COCO detector classes (e.g., use 'hat' or 'cap' instead of 'beanie', 'glasses' or 'sunglasses' instead of 'spectacles', 'car' or 'land vehicle' instead of 'sedan', 'skyscraper' or 'tower' or 'building' instead of 'highrise', 'tree' or 'plant' instead of 'bush', 'flower' instead of 'blossom', 'lantern' instead of 'lamp', 'mobile phone' instead of 'smartphone').

Deconstruct the query into the following JSON schema:
1. "query_category": Classify as "Human_Action", "Cooking_Process", "Animal_Nature", "Multi_Scene_Transition", or "Other".
2. "action_or_queries": 3-4 natural English phrases describing the main focal event or object state. Include variations for unstated postures (both seated/ground and standing).
3. "formation_or_queries": 2-3 phrases capturing the layout, background, or environment.
4. "temporal_sequence": 
   - "t_minus_1": Pre-action context or Scene 1.
   - "t_0": Peak target action or Scene 2.
   - "t_plus_1": Post-action context or Scene 3.
5. "attribute_queries": 2-3 pure visual keywords/tags for accessories, colors, and objects.
   - CRITICAL: NO FULL SENTENCES. NO NUMBER COUNTS. CLIP cannot count numbers or parse complex syntax.
   - BAD: "three people wearing red hats and one person with glasses"
   - GOOD: ["red hats", "red caps", "eyeglasses", "glasses"]
6. "explicit_negative_rules": 3-4 strict "Reject if" rules for the Stage 3 VLM (put exact counts and constraints here, e.g. "Reject if fewer than 6 people", "Reject if not 3 red hats", "Reject if no glasses").
7. "required_objects": Standard canonical detector labels (e.g., ["person", "hat", "glasses"], ["pea", "squid", "pan"]).
8. "min_person_count": Minimum people required (0 if none mentioned).

EXAMPLE 1 (Human Action with Specific Attributes):
Query: "Cảnh quay một nhóm hơn 5 người xếp thành hàng tập thể dục, cùng thực hiện động tác hai tay chạm mũi chân. Trong nhóm chỉ có một người đeo kính và ba người đội nón có màu đỏ."
JSON Output: {"query_category": "Human_Action", "action_or_queries": ["people touching toes with both hands", "seated forward fold hamstring stretch touching feet", "people sitting on the ground reaching for toes with both hands", "people bending forward at waist touching toes"], "formation_or_queries": ["group of more than five people in a row", "line of people exercising outdoors on the ground"], "temporal_sequence": {"t_minus_1": "group preparing to stretch", "t_0": "touching toes with both hands", "t_plus_1": "returning from stretch"}, "attribute_queries": ["red hats", "red baseball caps", "eyeglasses", "glasses"], "explicit_negative_rules": ["Reject if fewer than 6 people", "Reject if not 3 red hats", "Reject if no glasses", "Reject if stretching arms overhead"], "required_objects": ["person", "hat", "glasses"], "min_person_count": 6}

EXAMPLE 2 (Cooking/Process):
Query: "Đoạn clip bắt đầu bằng việc đậu hà lan được bỏ vào với mực đang được xào trên chảo..."
JSON Output: {"query_category": "Cooking_Process", "action_or_queries": ["stir frying peas and squid in a pan", "cooking green peas and squid"], "formation_or_queries": ["close up of food in a pan", "plate of sliced onions and red peppers nearby"], "temporal_sequence": {"t_minus_1": "adding peas to squid in pan", "t_0": "stir frying ingredients together", "t_plus_1": "slow motion tossing food in the pan over fire"}, "attribute_queries": ["green peas", "red peppers", "squid"], "explicit_negative_rules": ["Reject if no squid or peas are visible", "Reject if not a cooking scene"], "required_objects": ["pan", "pea", "squid", "onion", "pepper", "fire"], "min_person_count": 0}

Output strictly valid JSON matching the schema above.
"""

    def tokenize_query(self, query: str, max_retries: int = 4) -> dict:
        import time
        prompt = f"{self.system_prompt}\n\nUser Query (Vietnamese): {query}\n\nJSON Output:"
        
        for attempt in range(1, max_retries + 1):
            try:
                if USE_NEW_SDK:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=prompt
                    )
                    raw_text = response.text.strip()
                else:
                    response = self.model.generate_content(prompt)
                    raw_text = response.text.strip()
                
                if "```json" in raw_text:
                    raw_text = raw_text.split("```json")[1].split("```")[0].strip()
                elif "```" in raw_text:
                    raw_text = raw_text.split("```")[1].split("```")[0].strip()
                    
                json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group(0))
                return json.loads(raw_text)
                
            except Exception as e:
                if attempt < max_retries:
                    wait_time = attempt * 1.5
                    print(f"   ⏳ [Tokenizer 503 / Busy] Retrying Gemma 4 31B in {wait_time:.1f}s (Attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"[!] Warning parsing query with {self.model_name}: {e}")
                    return {
                        "query_category": "Other",
                        "action_or_queries": [query, f"video showing {query}"],
                        "formation_or_queries": ["general scene"],
                        "temporal_sequence": {
                            "t_minus_1": "beginning of scene",
                            "t_0": query,
                            "t_plus_1": "end of scene"
                        },
                        "attribute_queries": [],
                        "explicit_negative_rules": [],
                        "required_objects": [],
                        "min_person_count": 0
                    }
