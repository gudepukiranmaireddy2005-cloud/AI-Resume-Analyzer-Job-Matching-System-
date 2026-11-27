import os
import re
import json
import torch
from torch.utils.data import Dataset

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1}

def tokenize(text: str) -> list:
    """Simple regex tokenizer for cleaning and splitting text."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\+\#\.\s]', ' ', text)
    tokens = [t.strip() for t in text.split() if len(t.strip()) > 1]
    return tokens

class Vocabulary:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.word2idx = dict(SPECIAL_TOKENS)
        self.idx2word = {idx: word for word, idx in SPECIAL_TOKENS.items()}
        self.word_counts = {}

    def build_vocab(self, text_list: list):
        for text in text_list:
            tokens = tokenize(text)
            for t in tokens:
                self.word_counts[t] = self.word_counts.get(t, 0) + 1

        idx = len(self.word2idx)
        for word, count in self.word_counts.items():
            if count >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1

    def encode(self, text: str, max_len: int = 128) -> list:
        tokens = tokenize(text)
        indices = [self.word2idx.get(t, SPECIAL_TOKENS["<UNK>"]) for t in tokens]
        if len(indices) < max_len:
            indices = indices + [SPECIAL_TOKENS["<PAD>"]] * (max_len - len(indices))
        else:
            indices = indices[:max_len]
        return indices

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx, "min_freq": self.min_freq}, f, indent=2)

    @classmethod
    def load(cls, filepath: str):
        vocab = cls()
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            vocab.word2idx = data["word2idx"]
            vocab.idx2word = {int(idx): word for word, idx in vocab.word2idx.items()}
            vocab.min_freq = data.get("min_freq", 1)
        return vocab

    def __len__(self):
        return len(self.word2idx)


class ResumeJobPairDataset(Dataset):
    def __init__(self, pairs: list, vocab: Vocabulary, max_len: int = 128):
        """
        pairs: list of tuples (resume_text, job_text, similarity_score_float)
        """
        self.pairs = pairs
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        r_text, j_text, score = self.pairs[idx]
        r_enc = torch.tensor(self.vocab.encode(r_text, self.max_len), dtype=torch.long)
        j_enc = torch.tensor(self.vocab.encode(j_text, self.max_len), dtype=torch.long)
        label = torch.tensor(score, dtype=torch.float32)
        return r_enc, j_enc, label
