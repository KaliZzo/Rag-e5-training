"""
FastAPI server for embedding and retrieval.
"""

import logging
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any

import faiss
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.models.embedding_model import EmbeddingModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Hebrew Embedding API",
    description="Embedding and retrieval API for Hebrew text",
    version="1.0.0",
)

# Global variables (loaded at startup)
model: Optional[EmbeddingModel] = None
index: Optional[faiss.Index] = None
corpus: Optional[List[str]] = None


# Request/Response models
class EmbedRequest(BaseModel):
    texts: List[str]
    is_query: bool = False
    normalize: bool = True


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    dimension: int
    count: int


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10


class SearchResult(BaseModel):
    text: str
    score: float
    rank: int


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_retrieved: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    index_loaded: bool
    corpus_size: int


@app.on_event("startup")
async def load_model_and_index():
    """Load model and index on startup."""
    global model, index, corpus
    
    # Get paths from environment or defaults
    import os
    model_path = os.getenv("MODEL_PATH", "models/production/latest/model")
    index_path = os.getenv("INDEX_PATH", "models/production/latest/index")
    
    logger.info(f"Loading model from: {model_path}")
    try:
        model = EmbeddingModel(
            model_name=model_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        logger.info(f"✓ Model loaded on {model.device}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model = None
    
    # Load index and corpus
    logger.info(f"Loading index from: {index_path}")
    try:
        index_file = Path(index_path) / "faiss.index"
        corpus_file = Path(index_path) / "corpus.pkl"
        
        if index_file.exists():
            index = faiss.read_index(str(index_file))
            logger.info(f"✓ Index loaded: {index.ntotal} vectors")
        else:
            logger.warning(f"Index not found: {index_file}")
            index = None
        
        if corpus_file.exists():
            with open(corpus_file, 'rb') as f:
                corpus = pickle.load(f)
            logger.info(f"✓ Corpus loaded: {len(corpus)} passages")
        else:
            logger.warning(f"Corpus not found: {corpus_file}")
            corpus = []
    
    except Exception as e:
        logger.error(f"Failed to load index: {e}")
        index = None
        corpus = []


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "service": "Hebrew Embedding API",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model and index else "degraded",
        model_loaded=model is not None,
        index_loaded=index is not None,
        corpus_size=len(corpus) if corpus else 0,
    )


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    """
    Embed texts.
    
    Args:
        request: EmbedRequest with texts and options
    
    Returns:
        Embeddings
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Encode
        embeddings = model.encode(
            request.texts,
            is_query=request.is_query,
            normalize_embeddings=request.normalize,
        )
        
        # Convert to list
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()
        
        embeddings_list = embeddings.tolist()
        
        return EmbedResponse(
            embeddings=embeddings_list,
            dimension=len(embeddings_list[0]) if embeddings_list else 0,
            count=len(embeddings_list),
        )
    
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search for similar passages.
    
    Args:
        request: SearchRequest with query and top_k
    
    Returns:
        Ranked search results
    """
    if model is None or index is None or corpus is None:
        raise HTTPException(status_code=503, detail="Model/Index not loaded")
    
    try:
        # Encode query
        query_embedding = model.encode_queries([request.query])
        
        if isinstance(query_embedding, torch.Tensor):
            query_embedding = query_embedding.cpu().numpy()
        
        query_embedding = query_embedding.astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = index.search(query_embedding, request.top_k)
        
        # Build results
        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
            if idx < len(corpus):
                results.append(SearchResult(
                    text=corpus[idx],
                    score=float(score),
                    rank=rank,
                ))
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_retrieved=len(results),
        )
    
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=Dict[str, Any])
async def stats():
    """Get index statistics."""
    if index is None or corpus is None:
        raise HTTPException(status_code=503, detail="Index not loaded")
    
    return {
        "corpus_size": len(corpus),
        "index_size": index.ntotal,
        "embedding_dimension": model.get_sentence_embedding_dimension() if model else 0,
        "model_device": model.device if model else "unknown",
    }

