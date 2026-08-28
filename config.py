import os
import glob
import sys


def list_kaggle_input_tree():
    """Returns a formatted list of all directories found inside /kaggle/input/ for diagnostics."""
    if not os.path.exists("/kaggle/input"):
        return "No /kaggle/input directory found."
    lines = []
    for root, dirs, files in os.walk("/kaggle/input"):
        level = root.replace("/kaggle/input", "").count(os.sep)
        if level > 6:
            continue
        indent = "  " * level
        folder_name = os.path.basename(root) or "/kaggle/input"
        file_count = len(files)
        lines.append(f"{indent}📂 {folder_name}/ ({file_count} files, {len(dirs)} subfolders) -> {root}")
    return "\n".join(lines[:40])


def find_component_path(candidate_names: list, required: bool = True) -> str:
    """
    Deep recursive, case-insensitive finder for dataset components across Kaggle, Colab, Drive, and local dirs.
    Handles arbitrary directory nesting (e.g. /kaggle/input/datasets/nguynhuyds/aic-dataset/...).
    """
    # 1. Check custom environment variables first
    for name in candidate_names:
        env_key = f"AIC_{name.upper().replace('-', '_')}_DIR"
        env_val = os.environ.get(env_key)
        if env_val and os.path.exists(env_val):
            return env_val

    # 2. Candidate root search paths
    search_roots = []
    if os.path.exists("/kaggle/input"):
        search_roots.append("/kaggle/input")
    if os.environ.get("AIC_BASE_DIR") and os.path.exists(os.environ.get("AIC_BASE_DIR")):
        search_roots.append(os.environ.get("AIC_BASE_DIR"))
    for extra in ["/content/aic_data", "/content/AICBaseline", "/content/drive/MyDrive/AICBaseline", "/kaggle/working", "."]:
        if os.path.exists(extra) and extra not in search_roots:
            search_roots.append(extra)

    clean_candidates = [c.lower().replace("_", "").replace("-", "") for c in candidate_names]

    # 3. Deep search with os.walk (no depth limit)
    for root_dir in search_roots:
        for dirpath, dirnames, filenames in os.walk(root_dir):
            folder_base = os.path.basename(dirpath).lower()
            folder_clean = folder_base.replace("_", "").replace("-", "")

            for c_clean, orig_name in zip(clean_candidates, candidate_names):
                if folder_clean == c_clean or folder_base == orig_name.lower():
                    # Must contain files or subfolders unless not required
                    if len(filenames) > 0 or len(dirnames) > 0 or not required:
                        return dirpath

    return None


def get_base_dir() -> str:
    """Resolves the primary base dataset directory."""
    env_dir = os.environ.get("AIC_BASE_DIR")
    if env_dir and os.path.exists(env_dir):
        return env_dir

    feat_dir = find_component_path(["clip-features", "clip_features", "features"], required=False)
    if feat_dir:
        return os.path.dirname(feat_dir)

    if os.path.exists("/kaggle/input"):
        return "/kaggle/input"

    for candidate in ["/content/aic_data", "/content/AICBaseline", "/content/drive/MyDrive/AICBaseline"]:
        if os.path.exists(candidate):
            return candidate

    return "."


def get_output_dir() -> str:
    """Resolves writable working directory for index and metadata."""
    env_out = os.environ.get("AIC_OUTPUT_DIR")
    if env_out and os.path.exists(env_out):
        return env_out

    if os.path.exists("/kaggle/working"):
        return "/kaggle/working"
    if os.path.exists("/content"):
        return "/content/aic_data"
    return "."


def get_dataset_layout() -> dict:
    """Returns resolved paths for all dataset components."""
    features_dir = find_component_path(["clip-features", "clip_features", "features"])
    map_dir = find_component_path(["map-keyframes", "map_keyframes", "map"])
    obj_dir = find_component_path(["objects", "object"])
    media_dir = find_component_path(["media-info", "media_info", "media"], required=False)
    keyframe_dir = find_component_path(["keyframes", "keyframe"], required=False)

    return {
        "base_dir": get_base_dir(),
        "output_dir": get_output_dir(),
        "features_dir": features_dir,
        "map_keyframes_dir": map_dir,
        "objects_dir": obj_dir,
        "media_info_dir": media_dir,
        "keyframes_dir": keyframe_dir
    }
