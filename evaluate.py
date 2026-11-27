import json
from src.evaluation.metrics import run_benchmark_evaluations

def main():
    print("=" * 70)
    print("  SkillGraph-XAI: Comparative Evaluation on Benchmark Dataset")
    print("  Metrics: Precision@3, Recall@3, MRR, NDCG@3")
    print("=" * 70)
    
    summary = run_benchmark_evaluations(k=3)
    
    header = f"{'Framework / Baseline':<28} | {'P@3':<8} | {'R@3':<8} | {'MRR':<8} | {'NDCG@3':<8}"
    print(header)
    print("-" * len(header))
    
    for model_name, metrics in summary.items():
        p = metrics.get('Precision@3', 0.0)
        r = metrics.get('Recall@3', 0.0)
        mrr = metrics.get('MRR', 0.0)
        ndcg = metrics.get('NDCG@3', 0.0)
        print(f"{model_name:<28} | {p:<8.4f} | {r:<8.4f} | {mrr:<8.4f} | {ndcg:<8.4f}")
        
    print("=" * 70)

if __name__ == "__main__":
    main()
