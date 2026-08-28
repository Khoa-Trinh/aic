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
        if level > 3:
            continue
        indent = "  " * level
        folder_name = os.path.basename(root) or "/kaggle/input"
        file_count = len(files)
        lines.append(f"{indent}📂 {folder_name}/ ({file_count} files, {len(dirs)} subfolders)")
    return "\n".join(lines[:30])


def find_component_path(candidate_names: list, required: bool = True) -> str:
    """
    Locates a specific dataset component folder (e.g. clip-features, map-keyframes)
    by searching across Kaggle inputs, Colab paths, and environment variables.
    """
    # 1. Check custom environment variable
    for name in candidate_names:
        env_key = f"AIC_{name.upper().replace('-', '_')}_DIR"
        env_val = os.environ.get(env_key)
        if env_val and os.path.exists(env_val):
            return env_val

    # 2. Check Kaggle mounted datasets (searching up to 3 levels deep)
    if os.path.exists("/kaggle/input"):
        for name in candidate_names:
            # Direct check e.g. /kaggle/input/clip-features or /kaggle/input/aicbaseline/clip-features
            matches = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
            for m in matches:
                if os.path.isdir(m) and (len(os.listdir(m)) > 0 or not required):
                    return m

    # 3. Check Colab and local directories
    search_roots = [
        os.environ.get("AIC_BASE_DIR", ""),
        "/content/aic_data",
        "/content/AICBaseline",
        "/content/drive/MyDrive/AICBaseline",
        "/kaggle/working",
        "."
    ]

    for root in search_roots:
        if not root or not os.path.exists(root):
            continue
        for name in candidate_names:
            candidate_path = os.path.join(root, name)
            if os.path.exists(candidate_path) and os.path.isdir(candidate_path):
                return candidate_path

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
        subdirs = [d for d in glob.glob("/kaggle/input/*") if os.path.isdir(d)]
        if len(subdirs) == 1:
            return subdirs[0]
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
