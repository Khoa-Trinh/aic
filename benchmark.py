import os
import sys
import time
import json
from tabulate import tabulate if False else None  # Standard pure python formatting

from main import EndToEndKISSystem

# ==========================================
# BENCHMARK SUITE CONFIGURATION
# ==========================================
BASE_DIR = os.environ.get("AIC_BASE_DIR", "/content/aic_data" if os.path.exists("/content/aic_data") else "/content/drive/MyDrive/AICBaseline")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

BENCHMARK_QUERIES = [
    {
        "id": "Q01",
        "category": "Human_Action",
        "query": "Cảnh quay một nhóm hơn 5 người xếp thành hàng tập thể dục, cùng thực hiện động tác hai tay chạm mũi chân. Trong nhóm chỉ có một người đeo kính và ba người đội nón có màu đỏ.",
        "expected_hint": "L30_V046 / Toe stretch"
    },
    {
        "id": "Q02",
        "category": "Cooking_Process",
        "query": "Đoạn clip bắt đầu bằng việc đậu hà lan được bỏ vào với mực đang được xào trên chảo, sau đó đảo đều đồ ăn trên bếp lửa.",
        "expected_hint": "Stir-fry squid & peas in pan"
    },
    {
        "id": "Q03",
        "category": "News_Studio",
        "query": "Bản tin thời sự 60 giây có người dẫn chương trình trong trường quay đưa tin tức thời sự.",
        "expected_hint": "60 Giây / Studio MC"
    },
    {
        "id": "Q04",
        "category": "City_Traffic",
        "query": "Cảnh quay từ trên cao nhìn xuống các tòa nhà cao ốc chọc trời và đường phố nhiều xe cộ qua lại ban ngày.",
        "expected_hint": "Aerial skyscraper & traffic"
    },
    {
        "id": "Q05",
        "category": "Education_Talk",
        "query": "Thầy giáo đứng giảng bài hướng dẫn học sinh ôn thi tốt nghiệp THPT môn Địa lý của Báo Thanh Niên.",
        "expected_hint": "Báo Thanh Niên / Địa lý exam"
    },
    {
        "id": "Q06",
        "category": "Cooking_Process",
        "query": "Chương trình Món ngon mỗi ngày hướng dẫn làm bún trộn ngũ sắc với đĩa thức ăn hấp dẫn.",
        "expected_hint": "Bún trộn ngũ sắc / VIVU TV"
    },
    {
        "id": "Q07",
        "category": "Nature_Landscape",
        "query": "Cảnh sông Mê Kông rộng lớn với thuyền ghe di chuyển trên dòng sông thiên nhiên miền Tây sông nước.",
        "expected_hint": "Tản mạn Mê Kông / River boats"
    },
    {
        "id": "Q08",
        "category": "Sports_Movement",
        "query": "Một nhóm thanh niên trẻ tham gia tập luyện thể dục thể thao ngoài trời trong công viên nhiều cây xanh.",
        "expected_hint": "Outdoor sports group"
    },
    {
        "id": "Q09",
        "category": "Festival_Art",
        "query": "Khung cảnh lễ hội rực rỡ với rất nhiều đèn lồng và lồng đèn phát sáng lung linh ban đêm.",
        "expected_hint": "Lantern festival night"
    },
    {
        "id": "Q10",
        "category": "Public_Transit",
        "query": "Hành khách ngồi trên chuyến tàu điện công cộng hoặc xe bus di chuyển qua các trạm dừng.",
        "expected_hint": "Train / bus interior passengers"
    }
]


def run_benchmark_suite(enable_vlm: bool = True, top_k: int = 5):
    print("=" * 75)
    print(" 🏁 SOTA MULTIMODAL KIS RETRIEVAL BENCHMARK SUITE")
    print("=" * 75)
    print(f"📁 Target Dataset Directory: {BASE_DIR}")
    print(f"🤖 Gemma 4 31B VLM Re-ranker: {'ENABLED (Stage 3)' if enable_vlm else 'DISABLED (Pure Fast Vector)'}")
    print(f"📊 Benchmark Queries:        {len(BENCHMARK_QUERIES)} Test Cases\n")

    kis = EndToEndKISSystem(
        base_dir=BASE_DIR,
        api_key=GEMINI_API_KEY,
        enable_vlm=enable_vlm
    )

    benchmark_records = []
    total_start_time = time.time()

    for idx, item in enumerate(BENCHMARK_QUERIES, start=1):
        q_id = item["id"]
        q_text = item["query"]
        q_cat = item["category"]
        hint = item["expected_hint"]

        print("\n" + "-" * 75)
        print(f"▶️ [{idx}/{len(BENCHMARK_QUERIES)}] Query {q_id} ({q_cat}): \"{q_text[:70]}...\"")
        print(f"   💡 Expected Hint: {hint}")
        print("-" * 75)

        t0 = time.time()
        try:
            # Stage 1: Tokenizer Timing
            t_tok_start = time.time()
            plan = kis.tokenizer.tokenize_query(q_text)
            tok_time = time.time() - t_tok_start

            predicted_cat = plan.get("query_category", "Unknown")

            # Stage 2: Vector & Coattail Timing
            t_vec_start = time.time()
            vec_candidates = kis.search_engine.execute_search_plan(
                plan,
                top_k=top_k,
                raw_query=q_text
            )
            vec_time = time.time() - t_vec_start

            # Stage 3: VLM Timing
            vlm_time = 0.0
            final_candidates = vec_candidates
            if enable_vlm and kis.vlm_reranker and vec_candidates:
                t_vlm_start = time.time()
                final_candidates = kis.vlm_reranker.rerank_candidates(q_text, plan, vec_candidates, top_n=top_k)
                vlm_time = time.time() - t_vlm_start

            total_q_time = time.time() - t0
            status = "✅ PASS" if len(final_candidates) > 0 else "❌ FAIL"

            top1 = final_candidates[0] if final_candidates else {}
            top1_str = f"{top1.get('video_id', 'None')} #{top1.get('keyframe_num', 0)} ({top1.get('time_formatted', '0s')})"
            top1_score = top1.get("score", 0.0)

            print(f"  ⚡ Latency: Total: {total_q_time:4.2f}s | Tokenizer: {tok_time:4.2f}s | Vector: {vec_time:4.2f}s | VLM: {vlm_time:4.2f}s")
            print(f"  🏆 Top-1 Candidate: {top1_str} (Score: {top1_score:.4f})")

            benchmark_records.append({
                "id": q_id,
                "category": q_cat,
                "predicted_cat": predicted_cat,
                "status": status,
                "total_time": total_q_time,
                "tok_time": tok_time,
                "vec_time": vec_time,
                "vlm_time": vlm_time,
                "top1_str": top1_str,
                "top1_score": top1_score
            })

        except Exception as e:
            print(f"  ❌ Error executing query {q_id}: {e}")
            benchmark_records.append({
                "id": q_id,
                "category": q_cat,
                "predicted_cat": "ERROR",
                "status": "❌ ERROR",
                "total_time": time.time() - t0,
                "tok_time": 0.0,
                "vec_time": 0.0,
                "vlm_time": 0.0,
                "top1_str": "ERROR",
                "top1_score": 0.0
            })

    # ==========================================
    # FINAL SUMMARY REPORT
    # ==========================================
    total_elapsed = time.time() - total_start_time
    avg_total = sum(r["total_time"] for r in benchmark_records) / len(benchmark_records)
    avg_tok = sum(r["tok_time"] for r in benchmark_records) / len(benchmark_records)
    avg_vec = sum(r["vec_time"] for r in benchmark_records) / len(benchmark_records)
    avg_vlm = sum(r["vlm_time"] for r in benchmark_records) / len(benchmark_records)
    pass_count = sum(1 for r in benchmark_records if "PASS" in r["status"])

    print("\n" + "=" * 80)
    print(" 📊 FINAL BENCHMARK EVALUATION REPORT")
    print("=" * 80)
    print(f"{'ID':<5} | {'Category':<16} | {'Status':<7} | {'Total':<6} | {'Tokenizer':<9} | {'Vector':<7} | {'VLM':<7} | {'Top-1 Result':<22}")
    print("-" * 80)
    for r in benchmark_records:
        print(f"{r['id']:<5} | {r['category']:<16} | {r['status']:<7} | {r['total_time']:5.2f}s | {r['tok_time']:8.2f}s | {r['vec_time']:6.2f}s | {r['vlm_time']:6.2f}s | {r['top1_str']:<22}")
    print("=" * 80)
    print(f"🎯 Success Rate:             {pass_count}/{len(benchmark_records)} ({pass_count/len(benchmark_records)*100:.1f}%)")
    print(f"⏱️ Average End-to-End Time:  {avg_total:.2f}s per query")
    print(f"  • Stage 1 (Tokenizer):     {avg_tok:.2f}s")
    print(f"  • Stage 2 (Vector/OR/Meta):{avg_vec:.2f}s")
    print(f"  • Stage 3 (VLM Re-ranker): {avg_vlm:.2f}s")
    print(f"🏁 Total Benchmark Runtime:  {total_elapsed:.1f}s ({total_elapsed/60:.1f} mins)")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Multimodal KIS Benchmark Suite")
    parser.add_argument("--no_vlm", action="store_true", help="Run benchmark without VLM (pure fast vector mode)")
    parser.add_argument("--top_k", type=int, default=5, help="Number of candidate keyframes to evaluate per query")
    args = parser.parse_args()

    run_benchmark_suite(enable_vlm=not args.no_vlm, top_k=args.top_k)
