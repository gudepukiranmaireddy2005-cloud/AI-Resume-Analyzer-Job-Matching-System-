import os
import json
from src.knowledge_graph.skill_graph import SkillKnowledgeGraph
from src.model.trainer import TrainedSemanticMatcher

class AdaptiveRanker:
    def __init__(self):
        self.kg = SkillKnowledgeGraph()
        self.semantic_matcher = TrainedSemanticMatcher()

    def calculate_experience_score(self, candidate_exp: float, required_exp: float) -> float:
        """Computes normalized experience score."""
        if required_exp <= 0:
            return 1.0
        if candidate_exp >= required_exp:
            # Full marks with a slight boost up to 1.0
            return 1.0
        # Partial credit if close
        ratio = candidate_exp / required_exp
        return max(0.2, min(0.95, round(ratio, 2)))

    def calculate_education_score(self, candidate_degrees: list, required_degree_str: str) -> float:
        """Matches candidate degrees against job degree specification."""
        if not required_degree_str or "any" in required_degree_str.lower():
            return 1.0
            
        cand_str = " ".join(candidate_degrees).lower()
        req_lower = required_degree_str.lower()
        
        # Check master / bachelor match
        if "master" in req_lower or "m.tech" in req_lower or "ph.d" in req_lower:
            if "master" in cand_str or "m.tech" in cand_str or "ph.d" in cand_str:
                return 1.0
            elif "bachelor" in cand_str or "b.tech" in cand_str:
                return 0.8
        elif "bachelor" in req_lower or "b.tech" in req_lower or "degree" in req_lower:
            if "bachelor" in cand_str or "b.tech" in cand_str or "master" in cand_str:
                return 1.0

        return 0.75

    def match_resume_to_job(self, resume_parsed: dict, job_data: dict) -> dict:
        """
        Calculates holistic, explainable multi-component matching score.
        """
        c_skills = resume_parsed.get("skills", [])
        j_skills = job_data.get("required_skills", [])
        pref_skills = job_data.get("preferred_skills", [])
        all_j_skills = list(set(j_skills + pref_skills))
        
        # 1. Exact Skill Match
        c_set = set([s.lower().strip() for s in c_skills])
        j_set = set([s.lower().strip() for s in j_skills])
        matched_required = list(c_set.intersection(j_set))
        missing_required = list(j_set - c_set)
        
        exact_score = len(matched_required) / len(j_set) if j_set else 1.0
        
        # 2. Knowledge Graph Skill Score
        kg_score = self.kg.compute_graph_similarity(c_skills, all_j_skills)
        
        # 3. Custom Scratch-Trained Neural Semantic Similarity
        r_text = f"{resume_parsed.get('raw_text', '')}"
        j_text = f"{job_data.get('title', '')} {' '.join(j_skills)} {job_data.get('description', '')}"
        semantic_score = self.semantic_matcher.compute_similarity(r_text, j_text)
        
        # 4. Experience Match
        candidate_exp = float(resume_parsed.get("experience_years", 0.0))
        required_exp = float(job_data.get("min_experience_years", 0.0))
        exp_score = self.calculate_experience_score(candidate_exp, required_exp)
        
        # 5. Education Match
        edu_score = self.calculate_education_score(
            resume_parsed.get("education", {}).get("degrees", []),
            job_data.get("required_degree", "")
        )
        
        # Adaptive Weights
        # Senior / Mid / Junior dynamic balance
        if required_exp >= 3.0:
            w_semantic = 0.25
            w_graph = 0.25
            w_exact = 0.25
            w_exp = 0.15
            w_edu = 0.10
        elif required_exp == 0.0: # Fresher friendly
            w_semantic = 0.30
            w_graph = 0.30
            w_exact = 0.25
            w_exp = 0.05
            w_edu = 0.10
        else:
            w_semantic = 0.25
            w_graph = 0.30
            w_exact = 0.25
            w_exp = 0.10
            w_edu = 0.10

        composite_score = (
            (w_exact * exact_score) +
            (w_graph * kg_score) +
            (w_semantic * semantic_score) +
            (w_exp * exp_score) +
            (w_edu * edu_score)
        )
        final_score_pct = round(composite_score * 100.0, 1)

        return {
            "overall_match_percentage": final_score_pct,
            "components": {
                "exact_skill_score": round(exact_score * 100.0, 1),
                "graph_skill_score": round(kg_score * 100.0, 1),
                "semantic_similarity_score": round(semantic_score * 100.0, 1),
                "experience_fit_score": round(exp_score * 100.0, 1),
                "education_fit_score": round(edu_score * 100.0, 1)
            },
            "weights": {
                "exact_skills": w_exact,
                "knowledge_graph": w_graph,
                "semantic_nlp": w_semantic,
                "experience": w_exp,
                "education": w_edu
            },
            "matched_required_skills": sorted(matched_required),
            "missing_required_skills": sorted(missing_required),
            "preferred_matched": sorted(list(c_set.intersection(set([s.lower() for s in pref_skills])))),
            "candidate_experience": candidate_exp,
            "required_experience": required_exp
        }
