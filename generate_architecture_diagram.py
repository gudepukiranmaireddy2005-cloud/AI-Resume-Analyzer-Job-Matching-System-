import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import shutil

# Initialize Figure with wide canvas and high DPI (300 DPI for print quality)
fig = plt.figure(figsize=(16, 12), dpi=300)
ax = fig.add_subplot(111)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Professional Engineering Color Palette
NAVY_DARK = "#0f172a"
BLUE_PRIMARY = "#1e40af"
BLUE_LIGHT = "#eff6ff"
BLUE_BORDER = "#3b82f6"

TEAL_DARK = "#0f766e"
TEAL_LIGHT = "#f0fdfa"
TEAL_BORDER = "#14b8a6"

PURPLE_DARK = "#581c87"
PURPLE_LIGHT = "#faf5ff"
PURPLE_BORDER = "#9333ea"

AMBER_DARK = "#92400e"
AMBER_LIGHT = "#fffbeb"
AMBER_BORDER = "#d97706"

GREEN_DARK = "#14532d"
GREEN_LIGHT = "#f0fdf4"
GREEN_BORDER = "#16a34a"

GRAY_BG = "#f8fafc"
GRAY_BORDER = "#94a3b8"
GRAY_TEXT = "#334155"

# Helper for drawing rounded cards
def draw_card(ax, x, y, w, h, bg_color, border_color, title, subtitle="", tag="", title_color="#0f172a", border_width=1.6):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.5,rounding_size=1.0",
        linewidth=border_width,
        edgecolor=border_color,
        facecolor=bg_color,
        zorder=2
    )
    ax.add_patch(box)
    
    # Optional small tag badge at top right
    if tag:
        tag_w = len(tag) * 1.0 + 3.0
        tag_box = patches.FancyBboxPatch(
            (x + w - tag_w - 1.2, y + h - 2.8), tag_w, 2.0,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            linewidth=0.8,
            edgecolor=border_color,
            facecolor="#ffffff",
            zorder=3
        )
        ax.add_patch(tag_box)
        ax.text(x + w - tag_w/2 - 1.2, y + h - 1.8, tag,
                ha='center', va='center', fontsize=6.8, fontweight='bold', color=title_color, zorder=4)

    # Title
    ax.text(x + w/2, y + h - 2.8, title, 
            ha='center', va='top', fontsize=10.5, fontweight='bold', color=title_color, zorder=3)
    
    # Subtitle / Details
    if subtitle:
        ax.text(x + w/2, y + (h - 3.0)/2, subtitle, 
                ha='center', va='center', fontsize=8.2, color=GRAY_TEXT, zorder=3, multialignment='center')

# Helper for directional arrows
def draw_arrow(ax, x1, y1, x2, y2, color=BLUE_PRIMARY, style='->', lw=1.8, connectionstyle="arc3,rad=0"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            connectionstyle=connectionstyle,
            shrinkA=1, shrinkB=1
        ),
        zorder=5
    )

# -------------------------------------------------------------
# 0. HEADER BANNER
# -------------------------------------------------------------
header_box = patches.FancyBboxPatch(
    (2, 91), 96, 7.5,
    boxstyle="round,pad=0.4,rounding_size=0.8",
    linewidth=2,
    edgecolor=BLUE_PRIMARY,
    facecolor="#1e3a8a",
    zorder=2
)
ax.add_patch(header_box)
ax.text(50, 96.0, "SkillGraph-XAI: Dual-Engine System Architecture", 
        ha='center', va='center', fontsize=15, fontweight='bold', color="#ffffff", zorder=3)
ax.text(50, 93.0, "Adaptive & Explainable NLP-based Framework for Intelligent Candidate-Job Matching (B.Tech Major Project)", 
        ha='center', va='center', fontsize=9.5, color="#93c5fd", zorder=3)

# -------------------------------------------------------------
# TIER 1: DATA INGESTION & PRIVACY SHIELD LAYER (Y: 76 to 89)
# -------------------------------------------------------------
t1_bg = patches.FancyBboxPatch((2, 75.5), 96, 14.0, boxstyle="round,pad=0.5,rounding_size=0.8",
                               linewidth=1.2, edgecolor=GRAY_BORDER, facecolor="#f8fafc", zorder=1)
ax.add_patch(t1_bg)
ax.text(4, 88.0, "TIER 1: DOCUMENT INGESTION & PRIVACY PRESERVATION LAYER", fontsize=8.5, fontweight='bold', color="#1e3a8a")

# Resume Box
draw_card(ax, 4, 76.5, 20, 9.5, "#ffffff", BLUE_BORDER, "Candidate Resume", 
          "Formats: .PDF, .DOCX, .TXT\nRaw Text Ingestion Stream", tag="INPUT", title_color=BLUE_PRIMARY)

# PII Shield Box
draw_card(ax, 28, 76.5, 20, 9.5, GREEN_LIGHT, GREEN_BORDER, "In-Memory PII Shield", 
          "Regex Auto-Redaction:\nPhone, Email, URL Masking\nZero Storage of Raw PII", tag="PRIVACY", title_color=GREEN_DARK)

# Job Description Box
draw_card(ax, 52, 76.5, 20, 9.5, "#ffffff", BLUE_BORDER, "Target Job Description", 
          "100% Custom User Input\nTitle, Min Exp, Skills, Degree", tag="INPUT", title_color=BLUE_PRIMARY)

# NLP Entity Parser Box
draw_card(ax, 76, 76.5, 20, 9.5, BLUE_LIGHT, BLUE_BORDER, "NLP Entity & Section Parser", 
          "Boundary Tokenization\nSkills, Experience Years, Degree", tag="EXTRACTION", title_color=BLUE_PRIMARY)

# Arrows Tier 1
draw_arrow(ax, 24.0, 81.25, 28.0, 81.25, color=BLUE_PRIMARY)
draw_arrow(ax, 48.0, 81.25, 76.0, 81.25, color=GREEN_DARK)
draw_arrow(ax, 72.0, 81.25, 76.0, 81.25, color=BLUE_PRIMARY)

# -------------------------------------------------------------
# TIER 2: DUAL-ENGINE INFERENCE LAYER (Y: 46 to 72)
# -------------------------------------------------------------
t2_bg = patches.FancyBboxPatch((2, 45.0), 96, 28.5, boxstyle="round,pad=0.5,rounding_size=0.8",
                               linewidth=1.2, edgecolor=GRAY_BORDER, facecolor="#ffffff", zorder=1)
ax.add_patch(t2_bg)
ax.text(4, 72.0, "TIER 2: DUAL INFERENCE ENGINES & COMPONENT FEATURE EXTRACTION", fontsize=8.5, fontweight='bold', color="#1e3a8a")

# Route parsed entities down to Engine 1 and Engine 2
draw_arrow(ax, 86, 76.5, 86, 73.5, color=BLUE_PRIMARY)
draw_arrow(ax, 86, 73.5, 24, 69.8, color=PURPLE_DARK, connectionstyle="arc3,rad=0.12")
draw_arrow(ax, 86, 73.5, 75, 69.8, color=TEAL_DARK, connectionstyle="arc3,rad=-0.12")

# Engine 1: Skill Knowledge Graph (Left Side)
draw_card(ax, 4, 46.5, 43, 23.0, PURPLE_LIGHT, PURPLE_BORDER, "ENGINE 1: Skill Knowledge Graph (NetworkX)", 
          "• Directed Skill Ontology: 60+ Nodes across 4 Engineering Tracks\n"
          "• Relations: 'child_of' (0.95), 'requires' (0.90), 'related_to' (0.85)\n"
          "• Shortest Path Topological Traversal with Exponential Distance Decay\n"
          "• Cognitive Transfer Bridges: Inferred Proximity (e.g., PyTorch -> Deep Learning)\n\n"
          "Output: Graph Proximity Score (S_graph in [0, 100])", 
          tag="ONTOLOGY", title_color=PURPLE_DARK)

# Engine 2: Custom Scratch Siamese BiLSTM (Right Side)
draw_card(ax, 53, 46.5, 43, 23.0, TEAL_LIGHT, TEAL_BORDER, "ENGINE 2: Scratch Siamese BiLSTM + Attention (PyTorch)", 
          "• 100% Trained from Scratch (Zero Pre-trained Weights / Zero BERT Dependency)\n"
          "• Trainable Dense Embedding (dim=128, vocabulary=375 domain tokens)\n"
          "• 2-Layer Bidirectional LSTM (Hidden=128, Output=256) for Contextual Semantics\n"
          "• Additive Self-Attention Pooling Head (Scalar Importance alpha_t)\n"
          "• Dense Projection (dim=64) + Pairwise Cosine Distance Metric\n\n"
          "Output: Contextual Semantic Similarity (S_sem in [0, 100])", 
          tag="DEEP LEARNING", title_color=TEAL_DARK)

# Middle Auxiliary Features Badge
aux_box = patches.FancyBboxPatch((38, 48.5), 24, 4.2, boxstyle="round,pad=0.3,rounding_size=0.5",
                                 linewidth=1.2, edgecolor=BLUE_BORDER, facecolor=BLUE_LIGHT, zorder=3)
ax.add_patch(aux_box)
ax.text(50, 50.6, "Auxiliary Features:\nExact Skills (S_skill) | Exp Fit (S_exp) | Degree (S_deg)", 
        ha='center', va='center', fontsize=7.2, fontweight='bold', color=BLUE_PRIMARY, multialignment='center')

# -------------------------------------------------------------
# TIER 3: SENIORITY-CALIBRATED ADAPTIVE FUSION ENGINE (Y: 28 to 42)
# -------------------------------------------------------------
t3_bg = patches.FancyBboxPatch((2, 28.0), 96, 15.0, boxstyle="round,pad=0.5,rounding_size=0.8",
                               linewidth=1.4, edgecolor=BLUE_PRIMARY, facecolor="#eff6ff", zorder=1)
ax.add_patch(t3_bg)
ax.text(4, 41.5, "TIER 3: SENIORITY-CALIBRATED ADAPTIVE MULTI-FACTOR RANKING ENGINE", fontsize=8.5, fontweight='bold', color="#1e3a8a")

# Fusion Formula Box
draw_card(ax, 4, 29.5, 44, 10.5, "#ffffff", BLUE_BORDER, "Mathematical Fusion Formula", 
          "S_overall = w_skill*S_skill + w_graph*S_graph + w_sem*S_sem + w_exp*S_exp + w_deg*S_deg\n"
          "Normalized Linear Constraint: SUM(w_i) = 1.0 (Output: Overall Fit %)", 
          tag="FUSION FORMULA", title_color=BLUE_PRIMARY)

# Seniority Calibration Matrix Box
draw_card(ax, 52, 29.5, 44, 10.5, "#ffffff", BLUE_BORDER, "Seniority-Calibrated Dynamic Re-weighting", 
          "• Junior (<2 yrs): Skills 50%, Graph 10%, Sem 15%, Exp 12%, Deg 13%\n"
          "• Mid-Level (2-5 yrs): Skills 42%, Graph 10%, Sem 15%, Exp 20%, Deg 13%\n"
          "• Senior (>5 yrs): Skills 32%, Graph 10%, Sem 10%, Exp 36%, Deg 12%", 
          tag="ADAPTIVE MATRIX", title_color=BLUE_PRIMARY)

# Connectors from Tier 2 to Tier 3
draw_arrow(ax, 25.5, 46.5, 25.5, 40.0, color=PURPLE_DARK)
draw_arrow(ax, 74.5, 46.5, 74.5, 40.0, color=TEAL_DARK)

# -------------------------------------------------------------
# TIER 4: XAI, SKILL GAP UPSKILLING & ENTERPRISE PERSISTENCE (Y: 2 to 25)
# -------------------------------------------------------------
t4_bg = patches.FancyBboxPatch((2, 2.5), 96, 23.5, boxstyle="round,pad=0.5,rounding_size=0.8",
                               linewidth=1.2, edgecolor=GRAY_BORDER, facecolor="#f8fafc", zorder=1)
ax.add_patch(t4_bg)
ax.text(4, 24.5, "TIER 4: EXPLAINABLE AI (XAI), MULTI-PLATFORM UPSKILLING & SECURE GOVERNANCE", fontsize=8.5, fontweight='bold', color="#1e3a8a")

# Connectors from Tier 3 to Tier 4
draw_arrow(ax, 18, 29.5, 15, 21.5, color=BLUE_PRIMARY)
draw_arrow(ax, 40, 29.5, 39, 21.5, color=AMBER_DARK)
draw_arrow(ax, 65, 29.5, 63, 21.5, color=GREEN_DARK)
draw_arrow(ax, 85, 29.5, 87, 21.5, color=NAVY_DARK)

# Box 1: Explainable AI (XAI)
draw_card(ax, 4, 3.8, 22, 17.5, "#ffffff", PURPLE_BORDER, "Explainable AI (XAI)", 
          "• Pentagonal Radar Chart\n"
          "• 5-Component Decomposition\n"
          "• Verified Strengths Badges\n"
          "• Natural Language Narrative\n"
          "  Diagnostic Assessment", 
          tag="INTERPRETABILITY", title_color=PURPLE_DARK)

# Box 2: Skill Gap & Upskilling
draw_card(ax, 28, 3.8, 22, 17.5, AMBER_LIGHT, AMBER_BORDER, "Skill Gap & Upskilling", 
          "• Mandatory vs Preferred Gaps\n"
          "• Estimated Learning Velocity\n"
          "• Phased Learning Roadmap\n"
          "• 5 Direct Learning Links:\n"
          "  Coursera, Udemy, YouTube,\n"
          "  freeCodeCamp, Official Docs", 
          tag="UPSKILLING", title_color=AMBER_DARK)

# Box 3: Cryptographic Storage
draw_card(ax, 52, 3.8, 22, 17.5, GREEN_LIGHT, GREEN_BORDER, "Cryptographic Security", 
          "• AES-256 Symmetric Cipher\n"
          "  (Fernet Key Specification)\n"
          "• Encrypted DB at Rest (SQLite)\n"
          "• Salted SHA-256 Passwords\n"
          "• Brute-Force Rate Limiting", 
          tag="SECURITY", title_color=GREEN_DARK)

# Box 4: Presentation & Roles
draw_card(ax, 76, 3.8, 22, 17.5, BLUE_LIGHT, BLUE_BORDER, "Role-Based Web Portal", 
          "• Streamlit UI (Port 8501)\n"
          "• Candidate Portal: Studio,\n"
          "  Results, Related Jobs, Upskill\n"
          "• Admin Console: Add Data,\n"
          "  IR Benchmarks, Retrain,\n"
          "  Non-Personal Account Stats", 
          tag="WEB PLATFORM", title_color=BLUE_PRIMARY)

# Save figure in high resolution (300 DPI)
output_path = r"c:\Users\Kiranmai\OneDrive\Pictures\Desktop\major project  4.1\architecture_diagram.png"
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#ffffff')
print(f"Architecture diagram successfully saved at: {output_path}")

# Copy to artifact directory
artifact_dir = r"C:\Users\Kiranmai\.gemini\antigravity\brain\86252361-ecec-46c9-a0dc-eb43e14bf107"
if os.path.exists(artifact_dir):
    artifact_copy = os.path.join(artifact_dir, "architecture_diagram.png")
    shutil.copyfile(output_path, artifact_copy)
    print(f"Copied to artifact directory: {artifact_copy}")
