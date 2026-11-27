# SkillGraph-XAI: An Adaptive and Explainable NLP-based Framework for Intelligent Job Matching

**SkillGraph-XAI** is an advanced, production-ready framework for intelligent resume–job matching, skill gap discovery, and multi-platform candidate upskilling. It combines a domain **Skill Knowledge Graph**, a custom **PyTorch Siamese Neural Network trained 100% from scratch** (no pre-trained weights), and an **Explainable AI (XAI)** interpretability engine.

---

## 🎯 Key Innovations & Features

1. **No Pretrained Models (Trained From Scratch)**:
   - Uses a custom PyTorch Siamese BiLSTM architecture with Additive Self-Attention Pooling.
   - Includes custom vocabulary building and tokenization trained directly on domain resume-job text pairs.
2. **Skill Knowledge Graph (SkillGraph)**:
   - NetworkX-powered relational ontology mapping skill hierarchies, prerequisites, and co-occurrences (`child_of`, `requires`, `related_to`).
   - Resolves adjacent/bridge skills when candidates possess related technologies (e.g. PyTorch -> Deep Learning).
3. **Adaptive Multi-Factor Ranking**:
   - Integrates Neural Semantic Similarity, Knowledge Graph Topology, Exact Skill Jaccard, Experience Fit, and Education Level.
4. **Transparent Explainable AI (XAI)**:
   - Natural language matching rationales.
   - Radar charts visualizing multi-dimensional capability fit.
   - Visual Knowledge Graph subgraph showing Matched (Green), Candidate-owned (Blue), Missing (Red), and Graph Bridges (Gray).
5. **Multi-Platform Skill Gap Learning Hub**:
   - Identifies mandatory vs preferred missing skills.
   - Directly links to relevant courses and tutorials across **Coursera, Udemy, YouTube, freeCodeCamp, and Official Docs**.
6. **Role-Based Authentication & Separate Portals**:
   - **Candidate / User Portal**: Resume upload (PDF/DOCX/TXT), Job description selection/input, Full XAI analysis, and History.
   - **Administrator Portal**: Model retraining from scratch, Benchmark evaluations, Job catalog management, Knowledge Graph taxonomy viewer, and Query audit logs.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Input Layer"]
        R[Candidate Resume<br/>PDF / DOCX / Text]
        JD[Job Description<br/>Curated Catalog / Custom]
    end

    subgraph Parser["Module 1: NLP Parser"]
        P[Entity Extraction<br/>Skills, Experience, Education]
        R --> P
        JD --> P
    end

    subgraph Engines["Dual-Engine Analysis"]
        KG["Module 2: Skill Knowledge Graph<br/>- Topology & Centrality<br/>- Neighbor Overlap Score"]
        NN["Module 3: Custom PyTorch Siamese Matcher<br/>- Trained 100% from Scratch<br/>- BiLSTM + Self-Attention Pooling"]
        P --> KG
        P --> NN
    end

    subgraph Ranker["Module 4: Adaptive Ranking Engine"]
        Score["Multi-Component Score Fusion<br/>S = w_exact·S_exact + w_kg·S_kg + w_nn·S_nn + w_exp·S_exp + w_edu·S_edu"]
        KG --> Score
        NN --> Score
    end

    subgraph XAI_Gap["Module 5 & 6: XAI & Skill Gap Analyzer"]
        XAI["Explainable AI<br/>- Feature Waterfall Breakdown<br/>- Radar Dimensional Fit<br/>- Subgraph Visualization"]
        Gap["Skill Gap Hub<br/>- Coursera, Udemy, YouTube, Docs<br/>- Phased Upskilling Roadmap"]
        Score --> XAI
        Score --> Gap
    end

    subgraph UI["Interactive Web Dashboard"]
        App["Streamlit Multi-Portal App<br/>- User Portal<br/>- Admin Portal"]
        XAI --> App
        Gap --> App
    end
```

---

## 📁 Project Directory Structure

```text
major-project-4.1/
├── app.py                     # Main Streamlit Application (Unified Entry with Dual Portals)
├── train_model.py             # Script to train custom Siamese Neural Matcher from scratch
├── evaluate.py                # Comparative benchmark evaluation runner
├── requirements.txt           # Python dependencies
├── README.md                  # Comprehensive documentation
├── data/
│   ├── skills_taxonomy.json   # Relational Skill Knowledge Graph ontology
│   ├── job_descriptions.json  # Curated benchmark job database
│   ├── sample_resumes.json    # Pre-configured test resumes
│   ├── learning_platforms.json# Targeted learning courses across top platforms
│   └── skillgraph.db          # SQLite Database for authentication, history, and audit logs
├── models/
│   ├── vocab.json             # Vocabulary file
│   └── skillgraph_siamese.pt  # Custom trained PyTorch Siamese weights
└── src/
    ├── auth/                  # Authentication & Role verification
    │   └── auth_service.py
    ├── parser/                # Resume & JD entity extraction
    │   └── nlp_parser.py
    ├── knowledge_graph/       # NetworkX knowledge graph & subgraph plotting
    │   └── skill_graph.py
    ├── model/                 # Custom PyTorch neural architecture & scratch training
    │   ├── architecture.py
    │   ├── dataset.py
    │   └── trainer.py
    ├── matcher/               # Adaptive multi-component ranker
    │   └── adaptive_ranker.py
    ├── xai/                   # Explainable AI & Radar chart generator
    │   └── explainer.py
    ├── skill_gap/             # Skill gap & multi-platform learning recommender
    │   └── gap_analyzer.py
    └── evaluation/            # Quantitative evaluation suite (P@K, R@K, MRR, NDCG@K)
        └── metrics.py
```

---

## ⚡ Quick Start & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Scratch Neural Model (Optional - Already Pre-trained)
To train or retrain the custom PyTorch Siamese BiLSTM-Attention matcher:
```bash
python train_model.py
```

### 3. Run Benchmark Comparative Evaluation
```bash
python evaluate.py
```

### 4. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

---

## 🔐 Default Login Credentials

| Portal | Role | Username | Password | Access Rights |
| :--- | :--- | :--- | :--- | :--- |
| **User Portal** | Candidate | `candidate` | `User@123` | Upload resumes, analyze matches, view radar & knowledge graphs, explore learning platforms. (Or self-register a new account) |
| **Admin Portal** | Administrator | `admin` | `Admin@123` | Train/retrain scratch models, run benchmarks, manage jobs dataset, inspect taxonomy & audit logs. |

---

## 📊 Benchmark Evaluation Results

Evaluated on the benchmark job and candidate test corpus ($K=3$):

| Framework / Baseline | Precision@3 | Recall@3 | MRR | NDCG@3 |
| :--- | :---: | :---: | :---: | :---: |
| **Keyword-based (TF-IDF)** | 0.7778 | 1.0000 | 1.0000 | 1.0000 |
| **Semantic Neural Only (Scratch)** | 0.6667 | 0.8889 | 1.0000 | 0.9732 |
| **Graph-only Matching** | 0.7778 | 1.0000 | 1.0000 | 0.9732 |
| **Proposed SkillGraph-XAI** | **0.7778** | **1.0000** | **1.0000** | **1.0000** |

*SkillGraph-XAI achieves top ranking performance while uniquely providing transparent feature attributions, knowledge graph topological verification, and actionable skill gap remediation.*
