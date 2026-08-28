import os
import sys
import json
import gradio as gr
from PIL import Image

from main import EndToEndKISSystem

# ==========================================
# SYSTEM INITIALIZATION
# ==========================================
BASE_DIR = os.environ.get("AIC_BASE_DIR", "/content/aic_data" if os.path.exists("/content/aic_data") else "/content/drive/MyDrive/AICBaseline")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

print("🚀 Starting Gradio Web App for Multimodal KIS...")
kis_system = EndToEndKISSystem(
    base_dir=BASE_DIR,
    api_key=GEMINI_API_KEY,
    enable_vlm=True
)

# Persistent Rocchio session state
session_state = {
    "last_query": "",
    "pos_ids": [],
    "neg_ids": [],
    "last_candidates": []
}


def search_fn(query: str, enable_vlm: bool, top_k: int):
    """Executes end-to-end multimodal search."""
    if not query.strip():
        return [], "⚠️ Please enter a search query.", "", ""

    # Reset feedback if query changed
    if query != session_state["last_query"]:
        session_state["pos_ids"] = []
        session_state["neg_ids"] = []
        session_state["last_query"] = query

    kis_system.enable_vlm = enable_vlm

    try:
        results = kis_system.process_query(
            query=query,
            pos_feedback_ids=session_state["pos_ids"],
            neg_feedback_ids=session_state["neg_ids"]
        )
        session_state["last_candidates"] = results

        # Format output gallery items
        gallery_items = []
        submission_lines = []

        for rank, cand in enumerate(results[:top_k], start=1):
            fpath = cand.get("frame_path", "")
            vid = cand.get("video_id", "")
            k_num = cand.get("keyframe_num", "")
            f_idx = cand.get("frame_idx", 0)
            pts = cand.get("pts_time", 0.0)
            score = cand.get("score", 0.0)

            time_str = cand.get("time_formatted", f"{int(pts)}s")
            sub_str = f"{vid},{f_idx},{pts:.2f}"
            submission_lines.append(f"Rank {rank}: {sub_str}")

            img = None
            if fpath and os.path.exists(fpath):
                try:
                    img = Image.open(fpath)
                except Exception:
                    pass

            caption = f"#{rank} | {vid} (KF #{k_num}) | Time: {time_str} | Score: {score:.3f}"
            if img:
                gallery_items.append((img, caption))

        sub_output = "\n".join(submission_lines)
        rocchio_status = f"🎯 Feedback Active: {len(session_state['pos_ids'])} Positives (+) | {len(session_state['neg_ids'])} Negatives (-)"
        
        return gallery_items, sub_output, rocchio_status, f"Found {len(results)} candidate scenes."

    except Exception as e:
        return [], f"❌ Error during search: {e}", "", ""


def feedback_fn(rank_num: int, is_positive: bool):
    """Applies Rocchio relevance steering to a candidate rank."""
    candidates = session_state.get("last_candidates", [])
    if not candidates or rank_num < 1 or rank_num > len(candidates):
        return "⚠️ Invalid rank number."

    target_cand = candidates[rank_num - 1]
    idx = target_cand.get("index_id")
    vid = target_cand.get("video_id", "")
    k_num = target_cand.get("keyframe_num", "")

    if is_positive:
        if idx not in session_state["pos_ids"]:
            session_state["pos_ids"].append(idx)
        action_msg = f"👍 Reinforced Rank {rank_num} ({vid} #{k_num}) in latent space!"
    else:
        if idx not in session_state["neg_ids"]:
            session_state["neg_ids"].append(idx)
        action_msg = f"👎 Penalized Rank {rank_num} ({vid} #{k_num}) from search direction!"

    return f"{action_msg}\n🎯 Active Feedback: {len(session_state['pos_ids'])} Pos (+) | {len(session_state['neg_ids'])} Neg (-). Click 'Search' to re-steer!"


def reset_feedback_fn():
    """Resets all Rocchio feedback vectors."""
    session_state["pos_ids"] = []
    session_state["neg_ids"] = []
    return "🔄 Rocchio steering reset to neutral vector."


# ==========================================
# GRADIO UI LAYOUT
# ==========================================
custom_css = """
.gradio-container { font-family: 'Inter', -apple-system, sans-serif; }
.main-title { text-align: center; margin-bottom: 4px; font-weight: 800; color: #1e293b; }
.sub-title { text-align: center; margin-bottom: 20px; color: #64748b; font-size: 14px; }
"""

with gr.Blocks(css=custom_css, title="SOTA Multimodal KIS Engine") as demo:
    gr.HTML("<h1 class='main-title'>🎬 SOTA Multimodal Video KIS Engine</h1>")
    gr.HTML("<p class='sub-title'>Powered by Gemma 4 31B Multimodal • OpenAI CLIP • FAISS Fast Vector Engine</p>")

    with gr.Row():
        with gr.Column(scale=4):
            query_input = gr.Textbox(
                label="Enter Search Query (Vietnamese or English)",
                placeholder="e.g. Cảnh quay một nhóm hơn 5 người xếp thành hàng tập thể dục, cùng thực hiện động tác hai tay chạm mũi chân...",
                lines=2
            )
            with gr.Row():
                search_btn = gr.Button("🔍 Search Video Keyframes", variant="primary", scale=2)
                vlm_toggle = gr.Checkbox(label="Enable Gemma 4 31B VLM Re-ranker", value=True, scale=1)
                topk_slider = gr.Slider(minimum=4, maximum=16, value=8, step=1, label="Candidates Count", scale=1)

            # Sample query buttons
            gr.Examples(
                examples=[
                    ["Cảnh quay một nhóm hơn 5 người xếp thành hàng tập thể dục, cùng thực hiện động tác hai tay chạm mũi chân. Trong nhóm chỉ có một người đeo kính và ba người đội nón có màu đỏ."],
                    ["Bản tin thời sự 60 giây có MC người dẫn chương trình trong trường quay."],
                    ["Chương trình ẩm thực món ngon mỗi ngày hướng dẫn nấu ăn."],
                    ["Phóng sự Báo Thanh Niên hướng dẫn ôn thi môn địa lý tốt nghiệp THPT."]
                ],
                inputs=query_input,
                label="💡 Quick Benchmark Examples"
            )

        with gr.Column(scale=2):
            status_box = gr.Textbox(label="Status & Diagnostics", value="System Ready.", interactive=False)
            rocchio_status_box = gr.Textbox(label="Rocchio Relevance Steering", value="No feedback active.", interactive=False)
            
            with gr.Row():
                rank_select = gr.Number(value=1, label="Target Rank #", precision=0)
                pos_btn = gr.Button("👍 Reinforce (+)", variant="secondary")
                neg_btn = gr.Button("👎 Reject (-)", variant="stop")
            
            reset_btn = gr.Button("🔄 Reset Feedback", variant="secondary")

    gr.HTML("<hr style='margin: 20px 0; border: 0; border-top: 1px solid #e2e8f0;'>")
    
    with gr.Row():
        with gr.Column(scale=3):
            gr.HTML("<h3>🏆 Top Retrieved Keyframe Candidates</h3>")
            results_gallery = gr.Gallery(
                label="Keyframes",
                show_label=False,
                elem_id="gallery",
                columns=[4],
                rows=[2],
                object_fit="contain",
                height="auto"
            )

        with gr.Column(scale=1):
            gr.HTML("<h3>📋 Official AIC Submission</h3>")
            submission_box = gr.Textbox(
                label="Submission Format: Video_ID,Frame_Idx,Timestamp",
                lines=10,
                interactive=False
            )

    # Event handlers
    search_btn.click(
        fn=search_fn,
        inputs=[query_input, vlm_toggle, topk_slider],
        outputs=[results_gallery, submission_box, rocchio_status_box, status_box]
    )
    query_input.submit(
        fn=search_fn,
        inputs=[query_input, vlm_toggle, topk_slider],
        outputs=[results_gallery, submission_box, rocchio_status_box, status_box]
    )

    pos_btn.click(
        fn=lambda r: feedback_fn(int(r), is_positive=True),
        inputs=[rank_select],
        outputs=[rocchio_status_box]
    )
    neg_btn.click(
        fn=lambda r: feedback_fn(int(r), is_positive=False),
        inputs=[rank_select],
        outputs=[rocchio_status_box]
    )
    reset_btn.click(
        fn=reset_feedback_fn,
        inputs=[],
        outputs=[rocchio_status_box]
    )


if __name__ == "__main__":
    demo.launch(share=True, debug=True)
