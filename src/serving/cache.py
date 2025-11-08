"""
Caching utilities for serving.
"""

import hashlib
import logging
from typing import Any, Optional, Dict
from functools import lru_cache

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """Simple in-memory cache for embeddings."""
    
    def __init__(self, max_size: int = 10000):
        """
        Initialize cache.
        
        Args:
            max_size: Maximum number of items to cache
        """
        self.max_size = max_size
        self.cache: Dict[str, Any] = {}
        self.hits = 0
        self.misses = 0
    
    def _make_key(self, text: str, is_query: bool) -> str:
        """Create cache key."""
        prefix = "q:" if is_query else "p:"
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        return f"{prefix}{text_hash}"
    
    def get(self, text: str, is_query: bool = False) -> Optional[Any]:
        """Get from cache."""
        key = self._make_key(text, is_query)
        
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        return None
    
    def put(self, text: str, embedding: Any, is_query: bool = False):
        """Put in cache."""
        key = self._make_key(text, is_query)
        
        # Simple eviction: clear cache if full
        if len(self.cache) >= self.max_size:
            logger.warning(f"Cache full ({self.max_size}), clearing...")
            self.cache.clear()
        
        self.cache[key] = embedding
    
    def stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        
        return {
            "size": len(self.cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
        }
    
    def clear(self):
        """Clear cache."""
        self.cache.clear()
        logger.info("Cache cleared")


# Global cache instance
_embedding_cache = EmbeddingCache(max_size=10000)


def get_cache() -> EmbeddingCache:
    """Get global cache instance."""
    return _embedding_cache

