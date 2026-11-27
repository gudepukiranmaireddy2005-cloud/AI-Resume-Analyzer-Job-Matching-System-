import os
import json
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .architecture import SiameseBiLSTMAttentionMatcher
from .dataset import Vocabulary, ResumeJobPairDataset

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")

def generate_training_corpus():
    """Generates synthetic and augmented pairs of resumes and job descriptions for training from scratch."""
    jobs_path = os.path.join(DATA_DIR, "job_descriptions.json")
    resumes_path = os.path.join(DATA_DIR, "sample_resumes.json")
    taxonomy_path = os.path.join(DATA_DIR, "skills_taxonomy.json")

    with open(jobs_path, "r", encoding="utf-8") as f:
        jobs = json.load(f)
    with open(resumes_path, "r", encoding="utf-8") as f:
        resumes = json.load(f)
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    all_texts = []
    pairs = []

    for j in jobs:
        j_text = f"{j['title']} {' '.join(j['required_skills'])} {' '.join(j['preferred_skills'])} {j['description']}"
        all_texts.append(j_text)

    for r in resumes:
        r_text = f"{r['target_role']} {' '.join(r['skills'])} {r['summary']} {r['projects']}"
        all_texts.append(r_text)

    for cat, skills in taxonomy.get("categories", {}).items():
        all_texts.append(f"{cat} {' '.join(skills)}")

    # Construct paired examples
    # 1. High match (identical domain / overlapping skills)
    for j in jobs:
        j_text = f"{j['title']} {' '.join(j['required_skills'])} {j['description']}"
        # Direct self similarity
        pairs.append((j_text, j_text, 1.0))
        
        # Candidate pairs
        for r in resumes:
            r_text = f"{r['target_role']} {' '.join(r['skills'])} {r['summary']}"
            r_skills = set([s.lower() for s in r['skills']])
            j_skills = set([s.lower() for s in j['required_skills']])
            overlap = len(r_skills.intersection(j_skills))
            total = len(j_skills) if j_skills else 1
            ratio = overlap / total
            
            # Label between 0.1 and 0.95
            score = max(0.05, min(0.95, ratio))
            pairs.append((r_text, j_text, score))

    # Add synthetic contrastive pairs
    domains = list(taxonomy.get("categories", {}).keys())
    for i in range(len(domains)):
        cat_a = domains[i]
        skills_a = " ".join(taxonomy["categories"][cat_a])
        # Positive pair within domain
        pairs.append((f"Engineer specialized in {cat_a} with skills {skills_a}", f"Hiring for {cat_a}: {skills_a}", 0.95))
        
        # Negative pairs across unrelated domains
        for j in range(len(domains)):
            if i != j:
                cat_b = domains[j]
                skills_b = " ".join(taxonomy["categories"][cat_b])
                pairs.append((f"Professional in {cat_a} with skills {skills_a}", f"Job opening for {cat_b} requiring {skills_b}", 0.05))

    return all_texts, pairs

def train_scratch_matcher(epochs: int = 15, batch_size: int = 8, lr: float = 0.002, progress_callback=None):
    """
    Trains SiameseBiLSTMAttentionMatcher entirely from scratch.
    No pre-trained weights used.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    vocab_path = os.path.join(MODEL_DIR, "vocab.json")
    weights_path = os.path.join(MODEL_DIR, "skillgraph_siamese.pt")

    all_texts, pairs = generate_training_corpus()

    # Build and save vocabulary
    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(all_texts + [p[0] for p in pairs] + [p[1] for p in pairs])
    vocab.save(vocab_path)

    dataset = ResumeJobPairDataset(pairs, vocab, max_len=128)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseBiLSTMAttentionMatcher(vocab_size=len(vocab), embed_dim=128, hidden_dim=128, out_dim=64).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    history = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for r_ids, j_ids, targets in dataloader:
            r_ids, j_ids, targets = r_ids.to(device), j_ids.to(device), targets.to(device)
            optimizer.zero_grad()
            preds, _, _ = model(r_ids, j_ids)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        history.append(avg_loss)
        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_loss)

    # Save model weights
    torch.save(model.state_dict(), weights_path)
    return {
        "status": "success",
        "epochs": epochs,
        "final_loss": round(history[-1], 5),
        "vocab_size": len(vocab),
        "dataset_pairs": len(pairs)
    }

class TrainedSemanticMatcher:
    _instance = None

    def __init__(self):
        self.vocab_path = os.path.join(MODEL_DIR, "vocab.json")
        self.weights_path = os.path.join(MODEL_DIR, "skillgraph_siamese.pt")
        self.model = None
        self.vocab = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_or_train()

    def load_or_train(self):
        if not (os.path.exists(self.vocab_path) and os.path.exists(self.weights_path)):
            # Train from scratch on first run
            train_scratch_matcher(epochs=12)

        try:
            self.vocab = Vocabulary.load(self.vocab_path)
            self.model = SiameseBiLSTMAttentionMatcher(vocab_size=len(self.vocab), embed_dim=128, hidden_dim=128, out_dim=64)
            self.model.load_state_dict(torch.load(self.weights_path, map_location=self.device, weights_only=True))
            self.model.to(self.device)
            self.model.eval()
        except Exception:
            # If load fails, train fresh
            train_scratch_matcher(epochs=12)
            self.vocab = Vocabulary.load(self.vocab_path)
            self.model = SiameseBiLSTMAttentionMatcher(vocab_size=len(self.vocab), embed_dim=128, hidden_dim=128, out_dim=64)
            self.model.load_state_dict(torch.load(self.weights_path, map_location=self.device, weights_only=True))
            self.model.to(self.device)
            self.model.eval()

    def compute_similarity(self, resume_text: str, job_text: str) -> float:
        if self.model is None or self.vocab is None:
            self.load_or_train()
        
        self.model.eval()
        with torch.no_grad():
            r_enc = torch.tensor([self.vocab.encode(resume_text, max_len=128)], dtype=torch.long).to(self.device)
            j_enc = torch.tensor([self.vocab.encode(job_text, max_len=128)], dtype=torch.long).to(self.device)
            sim_score, _, _ = self.model(r_enc, j_enc)
            return float(torch.clamp(sim_score, 0.0, 1.0).item())
