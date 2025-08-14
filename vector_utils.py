# app/vector_utils.py
from sentence_transformers import SentenceTransformer

# Global embedding model instance
_embedding_model = None

def get_embedding_model():
    """Get or create the embedding model singleton"""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model

# For backward compatibility, if you have code that imports these directly
embedding_model = get_embedding_model()