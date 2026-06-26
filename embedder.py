"""
embedder.py
-----------
Uses Sentence-BERT to convert text into semantic vectors.
Cosine similarity between two vectors tells us how similar
the meaning is — not just the words.

Team Aaravian | INDIA RUNS Hackathon 2026
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# We load the model once so it is not reloaded for every candidate
MODEL_NAME = "all-MiniLM-L6-v2"
_model = None


def get_model() -> SentenceTransformer:
    """
    Returns the loaded SBERT model.
    Loads it on first call and reuses after that.
    """
    global _model
    if _model is None:
        print(f"Loading Sentence-BERT model: {MODEL_NAME} ...")
        _model = SentenceTransformer(MODEL_NAME)
        print("Model loaded.")
    return _model


def embed(text: str) -> np.ndarray:
    """
    Converts a single string to a semantic embedding vector.
    """
    model = get_model()
    return model.encode(text, convert_to_numpy=True)


def embed_many(texts: list[str]) -> np.ndarray:
    """
    Converts a list of strings to embedding vectors (batched, faster).
    Returns a 2D array of shape (len(texts), embedding_dim).
    """
    model = get_model()
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def semantic_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Returns the cosine similarity between two vectors as a float between 0 and 1.
    """
    score = cosine_similarity(vec_a.reshape(1, -1), vec_b.reshape(1, -1))
    return float(score[0][0])
