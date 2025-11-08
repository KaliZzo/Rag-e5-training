"""
Embedding model wrapper.
Handles loading and encoding with sentence-transformers.
"""

import logging
from typing import List, Union, Dict, Any

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper for embedding models."""
    
    def __init__(
        self,
        model_name: str,
        max_seq_length: int = 512,
        device: str = None,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ):
        """
        Initialize embedding model.
        
        Args:
            model_name: HuggingFace model name or path
            max_seq_length: Maximum sequence length
            device: Device to use (cuda/cpu)
            query_prefix: Prefix for queries (E5 models)
            passage_prefix: Prefix for passages (E5 models)
        """
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        
        # Set device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Loading model: {model_name}")
        logger.info(f"Device: {self.device}")
        
        # Load model
        self.model = SentenceTransformer(model_name, device=self.device)
        self.model.max_seq_length = max_seq_length
        
        logger.info(f"Model loaded successfully")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        is_query: bool = False,
    ) -> torch.Tensor:
        """
        Encode texts to embeddings.
        
        Args:
            texts: Text or list of texts
            batch_size: Batch size for encoding
            show_progress_bar: Show progress bar
            normalize_embeddings: Normalize embeddings
            is_query: Whether texts are queries (add prefix)
        
        Returns:
            Embeddings tensor
        """
        # Add prefix if needed
        if isinstance(texts, str):
            texts = [texts]
        
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        elif not is_query and self.passage_prefix:
            texts = [self.passage_prefix + t for t in texts]
        
        # Encode
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=normalize_embeddings,
            convert_to_tensor=True,
        )
        
        return embeddings
    
    def encode_queries(
        self,
        queries: Union[str, List[str]],
        **kwargs
    ) -> torch.Tensor:
        """Encode queries."""
        return self.encode(queries, is_query=True, **kwargs)
    
    def encode_passages(
        self,
        passages: Union[str, List[str]],
        **kwargs
    ) -> torch.Tensor:
        """Encode passages."""
        return self.encode(passages, is_query=False, **kwargs)
    
    def save(self, output_path: str):
        """Save model."""
        logger.info(f"Saving model to {output_path}")
        self.model.save(output_path)
    
    def get_sentence_embedding_dimension(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()

