import os
import json
import networkx as nx
import matplotlib.pyplot as plt
from io import BytesIO
import base64

TAXONOMY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "skills_taxonomy.json")

class SkillKnowledgeGraph:
    def __init__(self, taxonomy_file: str = TAXONOMY_PATH):
        self.taxonomy_file = taxonomy_file
        self.graph = nx.DiGraph()
        self.undirected_graph = nx.Graph()
        self.build_graph()

    def build_graph(self):
        """Builds directed knowledge graph from taxonomy json file."""
        if not os.path.exists(self.taxonomy_file):
            return
            
        with open(self.taxonomy_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Add Category and Skill Nodes
        for cat, skills in data.get("categories", {}).items():
            self.graph.add_node(cat.lower(), type="category", label=cat)
            for skill in skills:
                s_norm = skill.lower().strip()
                self.graph.add_node(s_norm, type="skill", label=skill)
                # Link skill to its broad category
                self.graph.add_edge(s_norm, cat.lower(), relation="belongs_to", weight=0.8)

        # Add explicit relational edges
        for rel in data.get("relationships", []):
            s = rel["source"].lower().strip()
            t = rel["target"].lower().strip()
            w = float(rel.get("weight", 0.8))
            r_type = rel.get("type", "related_to")
            
            self.graph.add_node(s, type="skill", label=s)
            self.graph.add_node(t, type="skill", label=t)
            self.graph.add_edge(s, t, relation=r_type, weight=w)
            
        self.undirected_graph = self.graph.to_undirected()

    def get_related_skills(self, skill: str, max_depth: int = 1) -> list:
        """Finds skills directly connected or closely related in the knowledge graph."""
        s = skill.lower().strip()
        if not self.graph.has_node(s):
            return []
            
        related = []
        # Check out-edges and in-edges
        for target in self.graph.successors(s):
            edge_data = self.graph.get_edge_data(s, target)
            related.append({"skill": target, "relation": edge_data.get("relation", "related"), "weight": edge_data.get("weight", 0.8)})
        for source in self.graph.predecessors(s):
            edge_data = self.graph.get_edge_data(source, s)
            related.append({"skill": source, "relation": "prerequisite_of", "weight": edge_data.get("weight", 0.8)})
            
        return related

    def compute_graph_similarity(self, candidate_skills: list, job_skills: list) -> float:
        """
        Computes Knowledge Graph-aware skill similarity score [0.0 - 1.0].
        Considers direct matches, sub-concept matches (child-to-parent), and neighbor distance.
        """
        if not job_skills:
            return 1.0
        if not candidate_skills:
            return 0.0

        c_set = set([s.lower().strip() for s in candidate_skills])
        j_set = set([s.lower().strip() for s in job_skills])

        # Exact intersection
        exact_matches = c_set.intersection(j_set)
        total_score = len(exact_matches) * 1.0

        # Partial & relational match for missing skills
        unmatched_job_skills = j_set - exact_matches
        for js in unmatched_job_skills:
            best_rel_score = 0.0
            for cs in c_set:
                # Check direct graph path
                if self.undirected_graph.has_node(js) and self.undirected_graph.has_node(cs):
                    try:
                        path_len = nx.shortest_path_length(self.undirected_graph, source=cs, target=js)
                        if path_len == 1:
                            best_rel_score = max(best_rel_score, 0.75)
                        elif path_len == 2:
                            best_rel_score = max(best_rel_score, 0.50)
                        elif path_len == 3:
                            best_rel_score = max(best_rel_score, 0.25)
                    except nx.NetworkXNoPath:
                        pass
            total_score += best_rel_score

        # Normalize over required job skills
        norm_score = total_score / len(j_set)
        return min(1.0, round(norm_score, 4))

    def generate_subgraph_figure(self, candidate_skills: list, job_skills: list):
        """
        Builds a visually striking Matplotlib figure of the matched/missing Skill Graph.
        Returns a base64 encoded PNG string.
        """
        c_set = set([s.lower().strip() for s in candidate_skills])
        j_set = set([s.lower().strip() for s in job_skills])
        
        all_relevant = c_set.union(j_set)
        if not all_relevant:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, "No skills detected for graph visualization", ha="center", va="center")
            ax.axis("off")
            return fig

        # Build induced subgraph with relevant nodes and intermediate neighbors
        sub_nodes = set(all_relevant)
        for s in all_relevant:
            if self.undirected_graph.has_node(s):
                neighbors = list(self.undirected_graph.neighbors(s))[:3]
                sub_nodes.update(neighbors)

        sub_g = self.undirected_graph.subgraph(sub_nodes).copy()
        
        # Color mapping: Green = Matched, Orange = Candidate Only, Red = Missing Job Skill, Gray = Bridge
        node_colors = []
        node_sizes = []
        for n in sub_g.nodes():
            if n in c_set and n in j_set:
                node_colors.append("#2ecc71")  # Green (Matched)
                node_sizes.append(1800)
            elif n in c_set:
                node_colors.append("#3498db")  # Blue (Candidate Owned)
                node_sizes.append(1400)
            elif n in j_set:
                node_colors.append("#e74c3c")  # Red (Missing Required)
                node_sizes.append(1600)
            else:
                node_colors.append("#95a5a6")  # Gray (Ontology Bridge)
                node_sizes.append(900)

        fig, ax = plt.subplots(figsize=(9, 6), facecolor="#ffffff")
        pos = nx.spring_layout(sub_g, k=0.6, seed=42)
        
        nx.draw_networkx_nodes(sub_g, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9, ax=ax)
        nx.draw_networkx_edges(sub_g, pos, edge_color="#bdc3c7", width=1.5, style="dashed", ax=ax)
        nx.draw_networkx_labels(sub_g, pos, font_size=9, font_family="sans-serif", font_weight="bold", ax=ax)
        
        # Custom Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label='Matched Skill (Candidate & Job)', markerfacecolor='#2ecc71', markersize=12),
            Line2D([0], [0], marker='o', color='w', label='Candidate Skill Only', markerfacecolor='#3498db', markersize=12),
            Line2D([0], [0], marker='o', color='w', label='Missing Job Skill (Gap)', markerfacecolor='#e74c3c', markersize=12),
            Line2D([0], [0], marker='o', color='w', label='Knowledge Graph Bridge', markerfacecolor='#95a5a6', markersize=10)
        ]
        ax.legend(handles=legend_elements, loc='upper left', frameon=True, fontsize=8)
        ax.set_title("SkillGraph-XAI: Knowledge Graph Skill Overlap & Topology", fontsize=12, fontweight="bold", pad=12)
        ax.axis("off")
        plt.tight_layout()
        return fig
