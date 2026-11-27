import os
import json

PLATFORMS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "learning_platforms.json")

class SkillGapAnalyzer:
    def __init__(self, platforms_file: str = PLATFORMS_PATH):
        self.platforms_file = platforms_file
        self.catalog = self.load_catalog()

    def load_catalog(self) -> dict:
        if os.path.exists(self.platforms_file):
            try:
                with open(self.platforms_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def get_learning_resources_for_skill(self, skill: str) -> list:
        """Retrieves targeted courses across different platforms for a given skill."""
        s_norm = skill.lower().strip()
        if s_norm in self.catalog:
            return self.catalog[s_norm].get("platforms", [])
        
        # Fallback to dynamically constructed search links for known major platforms
        return [
            {
                "name": "Coursera",
                "course": f"{skill.title()} Specialization & Professional Certificate",
                "url": f"https://www.coursera.org/search?query={skill}",
                "level": "Accredited / Interactive",
                "type": "University Specialization"
            },
            {
                "name": "Udemy",
                "course": f"Complete {skill.title()} Bootcamp 2025",
                "url": f"https://www.udemy.com/courses/search/?q={skill}",
                "level": "Hands-on Project",
                "type": "Video Bootcamp"
            },
            {
                "name": "YouTube",
                "course": f"{skill.title()} Crash Course & Full Tutorial",
                "url": f"https://www.youtube.com/results?search_query={skill}+tutorial+crash+course",
                "level": "Free Self-Paced",
                "type": "Video Playlist"
            },
            {
                "name": "freeCodeCamp / Docs",
                "course": f"{skill.title()} Interactive Guide & Documentation",
                "url": f"https://www.google.com/search?q={skill}+documentation+tutorial",
                "level": "Reference & Exercises",
                "type": "Documentation"
            }
        ]

    def analyze_skill_gaps(self, candidate_skills: list, required_skills: list, preferred_skills: list) -> dict:
        """
        Categorizes missing skills into High (Mandatory) vs Medium (Preferred),
        and attaches curated learning platforms.
        """
        c_set = set([s.lower().strip() for s in candidate_skills])
        r_set = set([s.lower().strip() for s in required_skills])
        p_set = set([s.lower().strip() for s in preferred_skills])

        missing_required = list(r_set - c_set)
        missing_preferred = list(p_set - c_set)

        gap_cards = []

        # High priority missing required skills
        for s in missing_required:
            platforms = self.get_learning_resources_for_skill(s)
            gap_cards.append({
                "skill": s.title(),
                "priority": "High (Mandatory Requirement)",
                "badge_color": "danger",
                "platforms": platforms,
                "impact": "Crucial for passing initial resume screening."
            })

        # Medium priority missing preferred skills
        for s in missing_preferred:
            platforms = self.get_learning_resources_for_skill(s)
            gap_cards.append({
                "skill": s.title(),
                "priority": "Medium (Preferred / Bonus)",
                "badge_color": "warning",
                "platforms": platforms,
                "impact": "Enhances candidate competitiveness for shortlist ranking."
            })

        # Learning roadmap steps
        roadmap = []
        if missing_required:
            roadmap.append(f"Phase 1: Master core required tool(s) **{', '.join([s.title() for s in missing_required[:2]])}** to bridge primary qualification gap.")
        if len(missing_required) > 2:
            roadmap.append(f"Phase 2: Complete supplementary requirements **{', '.join([s.title() for s in missing_required[2:]])}** with hands-on mini-projects.")
        if missing_preferred:
            roadmap.append(f"Phase 3: Differentiate your profile by learning preferred tools **{', '.join([s.title() for s in missing_preferred[:2]])}**.")
            
        return {
            "total_missing_count": len(gap_cards),
            "missing_required_count": len(missing_required),
            "missing_preferred_count": len(missing_preferred),
            "gap_details": gap_cards,
            "roadmap": roadmap
        }
