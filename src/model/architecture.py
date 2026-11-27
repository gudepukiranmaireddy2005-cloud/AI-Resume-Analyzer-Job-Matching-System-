import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionPooling(nn.Module):
    """Additive self-attention mechanism to compress token embeddings into a sentence representation."""
    def __init__(self, hidden_dim):
        super(AttentionPooling, self).__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, rnn_outputs, mask=None):
        # rnn_outputs: [batch_size, seq_len, hidden_dim]
        scores = self.attn(rnn_outputs).squeeze(-1) # [batch_size, seq_len]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1) # [batch_size, seq_len, 1]
        context = torch.sum(rnn_outputs * weights, dim=1) # [batch_size, hidden_dim]
        return context, weights


class SiameseBiLSTMAttentionMatcher(nn.Module):
    """
    Custom Siamese Neural Network trained from scratch for Resume-Job Semantic Matching.
    Consists of:
    1. Custom Learned Embedding Layer
    2. Bidirectional LSTM for contextual word representations
    3. Self-Attention Pooling for salient skill feature aggregation
    4. Projection Head & Cosine Similarity layer
    """
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, out_dim: int = 64, dropout: float = 0.2):
        super(SiameseBiLSTMAttentionMatcher, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0
        )
        self.attention = AttentionPooling(hidden_dim * 2)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward_single(self, input_ids):
        # input_ids: [batch_size, seq_len]
        mask = (input_ids != 0).long()
        embedded = self.embedding(input_ids) # [batch, seq, embed_dim]
        lstm_out, _ = self.bilstm(embedded) # [batch, seq, hidden_dim * 2]
        pooled, _ = self.attention(lstm_out, mask=mask) # [batch, hidden_dim * 2]
        projected = self.projection(pooled) # [batch, out_dim]
        # L2 normalize
        norm_rep = F.normalize(projected, p=2, dim=-1)
        return norm_rep

    def forward(self, resume_ids, job_ids):
        u = self.forward_single(resume_ids)
        v = self.forward_single(job_ids)
        # Cosine similarity in range [-1, 1] scaled to [0, 1]
        cosine_sim = F.cosine_similarity(u, v, dim=-1)
        # Scale to [0, 1]
        sim_score = (cosine_sim + 1.0) / 2.0
        return sim_score, u, v
