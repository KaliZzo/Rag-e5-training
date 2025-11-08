"""
Build FAISS/HNSW index for fast retrieval.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Union

import faiss
import numpy as np
import torch

from src.models.embedding_model import EmbeddingModel

logger = logging.getLogger(__name__)


class IndexBuilder:
    """Build and save FAISS index."""
    
    def __init__(
        self,
        model_path: str,
        device: str = None,
    ):
        """
        Initialize index builder.
        
        Args:
            model_path: Path to embedding model
            device: Device to use
        """
        self.model_path = model_path
        
        # Load model
        logger.info(f"Loading model from {model_path}")
        self.model = EmbeddingModel(
            model_name=model_path,
            device=device,
        )
        
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.embedding_dim}")
    
    def load_corpus(self, corpus_paths: Union[Path, List[Path]]) -> List[str]:
        """
        Load corpus from file(s).
        
        Args:
            corpus_paths: Path or list of paths to corpus files
        
        Returns:
            List of passages
        """
        if isinstance(corpus_paths, (str, Path)):
            corpus_paths = [corpus_paths]
        
        all_passages = []
        for path in corpus_paths:
            path = Path(path)
            if not path.exists():
                logger.warning(f"Corpus file not found: {path}")
                continue
            
            with open(path, 'r', encoding='utf-8') as f:
                passages = [line.strip() for line in f if line.strip()]
            
            all_passages.extend(passages)
            logger.info(f"Loaded {len(passages)} passages from {path}")
        
        logger.info(f"Total corpus size: {len(all_passages)} passages")
        return all_passages
    
    def build_index(
        self,
        corpus: List[str],
        index_type: str = "flat",
        batch_size: int = 32,
    ) -> faiss.Index:
        """
        Build FAISS index.
        
        Args:
            corpus: List of passages
            index_type: Index type ('flat', 'ivf', 'hnsw')
            batch_size: Batch size for encoding
        
        Returns:
            FAISS index
        """
        logger.info(f"Building {index_type.upper()} index for {len(corpus)} documents...")
        
        # Encode corpus
        logger.info("Encoding corpus...")
        embeddings = self.model.encode_passages(
            corpus,
            batch_size=batch_size,
            show_progress_bar=True,
        )
        
        # Convert to numpy
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        
        embeddings = embeddings.astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Build index
        if index_type == "flat":
            # Exact search (slowest but most accurate)
            index = faiss.IndexFlatIP(self.embedding_dim)
            
        elif index_type == "ivf":
            # IVF index (faster, approximate)
            nlist = min(100, len(corpus) // 10)  # Number of clusters
            quantizer = faiss.IndexFlatIP(self.embedding_dim)
            index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist)
            index.train(embeddings)
            
        elif index_type == "hnsw":
            # HNSW index (fast, accurate)
            M = 32  # Number of connections per layer
            index = faiss.IndexHNSWFlat(self.embedding_dim, M)
            index.hnsw.efConstruction = 40
            
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        # Add vectors
        logger.info("Adding vectors to index...")
        index.add(embeddings)
        
        logger.info(f"✓ Index built: {index.ntotal} vectors")
        return index
    
    def save_index(
        self,
        index: faiss.Index,
        corpus: List[str],
        output_dir: Path,
    ):
        """
        Save index and metadata.
        
        Args:
            index: FAISS index
            corpus: Corpus passages
            output_dir: Output directory
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save index
        index_path = output_dir / "faiss.index"
        faiss.write_index(index, str(index_path))
        logger.info(f"✓ Index saved to: {index_path}")
        
        # Save corpus (for retrieval)
        corpus_path = output_dir / "corpus.pkl"
        with open(corpus_path, 'wb') as f:
            pickle.dump(corpus, f)
        logger.info(f"✓ Corpus saved to: {corpus_path}")
        
        # Save metadata
        metadata = {
            "model_path": self.model_path,
            "num_documents": len(corpus),
            "embedding_dim": self.embedding_dim,
            "index_type": "faiss",
        }
        
        metadata_path = output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"✓ Metadata saved to: {metadata_path}")
    
    def build_and_save(
        self,
        corpus_paths: Union[Path, List[Path]],
        output_dir: Path,
        index_type: str = "flat",
        batch_size: int = 32,
    ):
        """
        Build and save index in one step.
        
        Args:
            corpus_paths: Path(s) to corpus files
            output_dir: Output directory
            index_type: Index type
            batch_size: Batch size
        """
        # Load corpus
        corpus = self.load_corpus(corpus_paths)
        
        if not corpus:
            raise ValueError("No passages loaded from corpus")
        
        # Build index
        index = self.build_index(
            corpus=corpus,
            index_type=index_type,
            batch_size=batch_size,
        )
        
        # Save
        self.save_index(
            index=index,
            corpus=corpus,
            output_dir=output_dir,
        )
        
        logger.info(f"\n✅ Index building completed!")
        logger.info(f"Output: {output_dir}")

