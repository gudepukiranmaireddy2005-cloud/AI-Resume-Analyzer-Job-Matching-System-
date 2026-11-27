import math
import json
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.knowledge_graph.skill_graph import SkillKnowledgeGraph
from src.matcher.adaptive_ranker import AdaptiveRanker

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")

def precision_at_k(actual_relevant: set, predicted_ranked: list, k: int) -> float:
    top_k = predicted_ranked[:k]
    hits = len(set(top_k).intersection(actual_relevant))
    return hits / k if k > 0 else 0.0

def recall_at_k(actual_relevant: set, predicted_ranked: list, k: int) -> float:
    if not actual_relevant:
        return 1.0
    top_k = predicted_ranked[:k]
    hits = len(set(top_k).intersection(actual_relevant))
    return hits / len(actual_relevant)

def reciprocal_rank(actual_relevant: set, predicted_ranked: list) -> float:
    for rank, doc_id in enumerate(predicted_ranked, start=1):
        if doc_id in actual_relevant:
            return 1.0 / rank
    return 0.0

def dcg_at_k(relevance_scores: list, k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        dcg += (2**rel - 1) / math.log2(i + 2)
    return dcg

def ndcg_at_k(actual_relevant: set, predicted_ranked: list, k: int) -> float:
    rel_scores = [1.0 if doc in actual_relevant else 0.0 for doc in predicted_ranked[:k]]
    actual_dcg = dcg_at_k(rel_scores, k)
    ideal_scores = sorted(rel_scores, reverse=True)
    ideal_dcg = dcg_at_k(ideal_scores, k)
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0

def run_benchmark_evaluations(k: int = 3):
    """
    Evaluates 4 architectures:
    1. Baseline 1: Keyword-based (TF-IDF Cosine)
    2. Baseline 2: Pure Semantic Neural Matcher
    3. Baseline 3: Graph-only Skill Matcher
    4. Proposed: SkillGraph-XAI (Adaptive Multi-factor Fusion)
    """
    with open(os.path.join(DATA_DIR, "job_descriptions.json"), "r", encoding="utf-8") as f:
        jobs = json.load(f)
    with open(os.path.join(DATA_DIR, "sample_resumes.json"), "r", encoding="utf-8") as f:
        resumes = json.load(f)

    ranker = AdaptiveRanker()
    kg = SkillKnowledgeGraph()

    # Ground truth mapping: which jobs are relevant for each candidate
    # Candidate 1: ML / Data Science (JOB-101, JOB-104, JOB-107)
    # Candidate 2: Frontend / Full Stack (JOB-102, JOB-106)
    # Candidate 3: DevOps / Cloud (JOB-105, JOB-103)
    ground_truth = {
        "CANDIDATE-01": {"JOB-101", "JOB-104", "JOB-107"},
        "CANDIDATE-02": {"JOB-102", "JOB-106"},
        "CANDIDATE-03": {"JOB-105", "JOB-103"}
    }

    job_texts = [f"{j['title']} {' '.join(j['required_skills'])} {j['description']}" for j in jobs]
    job_ids = [j['id'] for j in jobs]

    # Model scores accumulator
    results = {
        "Keyword-based (TF-IDF)": {"p": [], "r": [], "mrr": [], "ndcg": []},
        "Semantic Neural Only": {"p": [], "r": [], "mrr": [], "ndcg": []},
        "Graph-only Matching": {"p": [], "r": [], "mrr": [], "ndcg": []},
        "Proposed SkillGraph-XAI": {"p": [], "r": [], "mrr": [], "ndcg": []}
    }

    # Prepare TF-IDF
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_jobs = tfidf.fit_transform(job_texts)

    for cand in resumes:
        c_id = cand["id"]
        rel_set = ground_truth.get(c_id, set())
        cand_text = f"{cand['target_role']} {' '.join(cand['skills'])} {cand['summary']} {cand['projects']}"
        cand_parsed = {
            "raw_text": cand_text,
            "skills": cand["skills"],
            "experience_years": cand["experience_years"],
            "education": {"degrees": [cand["education"]]}
        }

        # 1. TF-IDF
        c_vec = tfidf.transform([cand_text])
        sims_tfidf = cosine_similarity(c_vec, tfidf_jobs).flatten()
        ranked_tfidf = [job_ids[i] for i in np.argsort(-sims_tfidf)]

        # 2. Semantic Neural Only
        sem_scores = [ranker.semantic_matcher.compute_similarity(cand_text, j_text) for j_text in job_texts]
        ranked_sem = [job_ids[i] for i in np.argsort(-np.array(sem_scores))]

        # 3. Graph-only
        graph_scores = [kg.compute_graph_similarity(cand["skills"], j["required_skills"]) for j in jobs]
        ranked_graph = [job_ids[i] for i in np.argsort(-np.array(graph_scores))]

        # 4. Proposed SkillGraph-XAI
        xai_scores = []
        for j in jobs:
            res = ranker.match_resume_to_job(cand_parsed, j)
            xai_scores.append(res["overall_match_percentage"])
        ranked_xai = [job_ids[i] for i in np.argsort(-np.array(xai_scores))]

        # Compute metrics for each
        for name, ranked in [
            ("Keyword-based (TF-IDF)", ranked_tfidf),
            ("Semantic Neural Only", ranked_sem),
            ("Graph-only Matching", ranked_graph),
            ("Proposed SkillGraph-XAI", ranked_xai)
        ]:
            results[name]["p"].append(precision_at_k(rel_set, ranked, k))
            results[name]["r"].append(recall_at_k(rel_set, ranked, k))
            results[name]["mrr"].append(reciprocal_rank(rel_set, ranked))
            results[name]["ndcg"].append(ndcg_at_k(rel_set, ranked, k))

    # Average metrics
    summary = {}
    for name, m in results.items():
        summary[name] = {
            f"Precision@{k}": round(float(np.mean(m["p"])), 4),
            f"Recall@{k}": round(float(np.mean(m["r"])), 4),
            "MRR": round(float(np.mean(m["mrr"])), 4),
            f"NDCG@{k}": round(float(np.mean(m["ndcg"])), 4)
        }

    return summary
