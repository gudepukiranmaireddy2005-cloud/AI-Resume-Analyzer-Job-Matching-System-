import os
import matplotlib.pyplot as plt
import numpy as np

class XAIExplainer:
    def __init__(self):
        pass

    def generate_explanations(self, match_result: dict, job_title: str) -> dict:
        """
        Generates interpretable explanations, strength summaries, and gap breakdowns.
        """
        comps = match_result.get("components", {})
        weights = match_result.get("weights", {})
        overall = match_result.get("overall_match_percentage", 0.0)
        
        matched_skills = match_result.get("matched_required_skills", [])
        missing_skills = match_result.get("missing_required_skills", [])
        pref_matched = match_result.get("preferred_matched", [])
        
        cand_exp = match_result.get("candidate_experience", 0.0)
        req_exp = match_result.get("required_experience", 0.0)

        # 1. Feature Attribution Breakdown (Contribution to overall score)
        contributions = {
            "Exact Skill Match": round(comps.get("exact_skill_score", 0.0) * weights.get("exact_skills", 0.25), 1),
            "Knowledge Graph Skill Fit": round(comps.get("graph_skill_score", 0.0) * weights.get("knowledge_graph", 0.30), 1),
            "Neural Semantic Alignment": round(comps.get("semantic_similarity_score", 0.0) * weights.get("semantic_nlp", 0.25), 1),
            "Experience Alignment": round(comps.get("experience_fit_score", 0.0) * weights.get("experience", 0.10), 1),
            "Education Qualifications": round(comps.get("education_fit_score", 0.0) * weights.get("education", 0.10), 1)
        }

        # 2. Key Strengths
        strengths = []
        if matched_skills:
            strengths.append(f"Direct match on core required skills: **{', '.join(matched_skills[:5])}**.")
        if comps.get("graph_skill_score", 0.0) >= 70.0:
            strengths.append("High SkillGraph topology alignment — candidate possesses relevant adjacent and domain-parent competencies.")
        if pref_matched:
            strengths.append(f"Bonus match on preferred / nice-to-have skills: **{', '.join(pref_matched)}**.")
        if cand_exp >= req_exp and req_exp > 0:
            strengths.append(f"Meets or exceeds required experience ({cand_exp} yrs vs {req_exp} yrs required).")
            
        if not strengths:
            strengths.append("Baseline foundational skills detected in resume.")

        # 3. Critical Gaps
        gaps = []
        if missing_skills:
            gaps.append(f"Missing mandatory job requirements: **{', '.join(missing_skills)}**.")
        if cand_exp < req_exp:
            gaps.append(f"Experience deficit: Candidate has {cand_exp} yrs, while the role requires {req_exp} yrs.")
        if comps.get("semantic_similarity_score", 0.0) < 50.0:
            gaps.append("Low contextual/project relevance: Resume text phrasing diverges from typical projects in this role.")

        # 4. Human-Readable Transparent Narrative
        if overall >= 75.0:
            rating_narrative = (
                f"**Strong Fit ({overall}%)**: The candidate is an excellent match for '{job_title}'. "
                f"Strong skill congruence ({comps.get('exact_skill_score')}%) and high semantic domain resonance "
                f"indicate that the candidate can adapt quickly to the responsibilities."
            )
        elif overall >= 55.0:
            rating_narrative = (
                f"**Moderate / Potential Fit ({overall}%)**: The candidate demonstrates fundamental domain capability for '{job_title}'. "
                f"While primary competencies are satisfied, bridging {len(missing_skills)} missing skills will substantially improve hiring likelihood."
            )
        else:
            rating_narrative = (
                f"**Developing Match ({overall}%)**: Candidate profile currently diverges from the core expectations for '{job_title}'. "
                f"Targeted upskilling on mandatory skills like {', '.join(missing_skills[:3])} is recommended prior to application."
            )

        return {
            "overall_score": overall,
            "contributions": contributions,
            "strengths": strengths,
            "gaps": gaps,
            "narrative": rating_narrative
        }

    def generate_radar_chart(self, components: dict):
        """Generates a Radar / Spider chart figure of candidate performance dimensions."""
        categories = ['Exact Skills', 'Knowledge Graph', 'Semantic NLP', 'Experience', 'Education']
        values = [
            components.get('exact_skill_score', 0.0),
            components.get('graph_skill_score', 0.0),
            components.get('semantic_similarity_score', 0.0),
            components.get('experience_fit_score', 0.0),
            components.get('education_fit_score', 0.0)
        ]
        
        num_vars = len(categories)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True), facecolor="#ffffff")
        ax.plot(angles, values, color='#2980b9', linewidth=2, linestyle='solid')
        ax.fill(angles, values, color='#3498db', alpha=0.35)
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(np.degrees(angles[:-1]), categories, fontsize=9, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(['25%', '50%', '75%', '100%'], color="grey", size=8)
        ax.set_title("XAI Multi-Dimensional Match Profile", size=11, fontweight="bold", pad=20)
        plt.tight_layout()
        return fig
