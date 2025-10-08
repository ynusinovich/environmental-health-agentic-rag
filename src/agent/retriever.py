"""
Hybrid retrieval system combining vector and keyword search.
Implements Reciprocal Rank Fusion (RRF) for result merging.
"""

import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, SearchParams
from elasticsearch import AsyncElasticsearch
import openai
from sentence_transformers import SentenceTransformer
from loguru import logger
import hashlib


@dataclass
class RetrievedDocument:
    """Retrieved document with score and metadata."""
    text: str
    score: float
    metadata: Dict[str, Any]
    source_type: str  # "vector", "text", or "hybrid"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "score": self.score,
            "metadata": self.metadata,
            "source_type": self.source_type
        }


class HybridRetriever:
    """Hybrid retriever combining vector and text search."""
    
    def __init__(
        self,
        qdrant_url: str,
        elasticsearch_url: str,
        collection_name: str,
        index_name: str,
        openai_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-3-small"
    ):
        # Initialize clients
        self.qdrant_client = QdrantClient(url=qdrant_url)
        self.es_client = AsyncElasticsearch([elasticsearch_url])
        
        self.collection_name = collection_name
        self.index_name = index_name
        
        # Initialize embedding model
        if openai_api_key:
            openai.api_key = openai_api_key
            self.embedding_model = embedding_model
            self.use_openai = True
            logger.info(f"Embeddings: OpenAI {self.embedding_model} (1536-d expected)")
        else:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.use_openai = False
            logger.info("Embeddings: SentenceTransformer all-MiniLM-L6-v2 (384-d expected)")
        
        # RRF parameters
        self.rrf_k = 60  # Constant for RRF formula
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_hybrid: bool = True,
        filters: Optional[Dict[str, Any]] = None,
        alpha: float = 0.5  # Weight for vector vs text (0.5 = equal)
    ) -> List[RetrievedDocument]:
        """
        Retrieve documents using hybrid search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            use_hybrid: Whether to use hybrid search (vs vector-only)
            filters: Optional filters for search
            alpha: Weight between vector (1.0) and text (0.0) search
        """
        if use_hybrid:
            # Get results from both sources
            vector_results, text_results = await asyncio.gather(
                self._vector_search(query, top_k * 2, filters),
                self._text_search(query, top_k * 2, filters)
            )
            
            # Merge results using RRF
            merged_results = self._reciprocal_rank_fusion(
                vector_results, 
                text_results,
                alpha=alpha
            )
            
            # Return top-k
            return merged_results[:top_k]
        else:
            # Vector-only search
            return await self._vector_search(query, top_k, filters)
    
    def _normalize_metadata(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unwrap payload['metadata'] if present and merge a few useful top-level fields.
        Ensures downstream code can reliably read metadata['source'], ['title'], etc.
        """
        base_md = dict(payload.get("metadata") or {})
        # Copy select top-level fields into metadata if missing
        for k in (
            "id", "source", "title", "type", "url", "timestamp",
            "reporting_area", "MonitoringLocationName",
            "DateObserved", "date_observed", "HourObserved", "hour_observed"
        ):
            if k in payload and k not in base_md:
                base_md[k] = payload[k]
        return base_md

    async def _vector_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedDocument]:
        """Perform vector similarity search."""
        try:
            # Generate query embedding
            query_embedding = await self._get_embedding(query)
            
            # Build Qdrant filter if provided
            qdrant_filter = None
            if filters:
                conditions = []
                for key, value in filters.items():
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value))
                    )
                if conditions:
                    qdrant_filter = Filter(must=conditions)
            
            # Search
            results = self.qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=qdrant_filter,
                search_params=SearchParams(
                    hnsw_ef=128,
                    exact=False
                )
            )
            
            # Convert to RetrievedDocument
            documents = []
            for result in results:
                payload = result.payload or {}
                md = self._normalize_metadata(payload)
                documents.append(
                    RetrievedDocument(
                        text=payload.get("text", ""),
                        score=result.score,
                        metadata=md,
                        source_type="vector",
                    )
                )
            return documents
            
        except Exception as e:
            logger.error(f"Vector search error: {e}")
            return []
    
    async def _text_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedDocument]:
        """Perform BM25 text search."""
        try:
            # Build Elasticsearch query
            es_query = {
                "multi_match": {
                    "query": query,
                    "fields": ["text^2", "title", "description"],
                    "type": "best_fields"
                }
            }
            
            # Add filters if provided
            if filters:
                filter_clauses = []
                for key, value in filters.items():
                    filter_clauses.append({"term": {key: value}})
                
                es_query = {
                    "bool": {
                        "must": es_query,
                        "filter": filter_clauses
                    }
                }
            
            # Search
            response = await self.es_client.search(
                index=self.index_name,
                body={
                    "query": es_query,
                    "size": top_k
                }
            )
            
            # Convert to RetrievedDocument
            documents = []
            for hit in response["hits"]["hits"]:
                src = hit.get("_source", {}) or {}
                md = self._normalize_metadata(src)
                documents.append(
                    RetrievedDocument(
                        text=src.get("text", ""),
                        score=hit.get("_score", 0.0),
                        metadata=md,
                        source_type="text",
                    )
                )
            return documents
            
        except Exception as e:
            logger.error(f"Text search error: {e}")
            return []
    
    def _reciprocal_rank_fusion(
        self,
        vector_results: List[RetrievedDocument],
        text_results: List[RetrievedDocument],
        alpha: float = 0.5
    ) -> List[RetrievedDocument]:
        """
        Merge results using Reciprocal Rank Fusion (RRF).
        
        RRF score = sum(1 / (k + rank))
        where k is a constant (typically 60) and rank is the position in each list.
        """
        # Create document ID to document mapping
        doc_map = {}
        doc_scores = {}
        
        # Process vector results
        for rank, doc in enumerate(vector_results, 1):
            doc_id = doc.metadata.get("id") or doc.text[:100]
            doc_map[doc_id] = doc
            
            # RRF score for vector results
            rrf_score = alpha * (1.0 / (self.rrf_k + rank))
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
        
        # Process text results
        for rank, doc in enumerate(text_results, 1):
            doc_id = doc.metadata.get("id") or doc.text[:100]
            doc_map[doc_id] = doc
            
            # RRF score for text results
            rrf_score = (1 - alpha) * (1.0 / (self.rrf_k + rank))
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_score
        
        # Sort by combined RRF score
        sorted_docs = sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Create merged results
        merged_results = []
        for doc_id, score in sorted_docs:
            doc = doc_map[doc_id]
            merged_doc = RetrievedDocument(
                text=doc.text,
                score=score,
                metadata=doc.metadata,
                source_type="hybrid"
            )
            merged_results.append(merged_doc)
        
        return merged_results
    
    async def _get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text."""
        if self.use_openai:
            try:
                response = await asyncio.to_thread(
                    openai.embeddings.create,
                    model=self.embedding_model,
                    input=text[:8000]
                )
                return response.data[0].embedding
            except Exception as e:
                logger.error(f"OpenAI embedding error: {e}")
                return [0.0] * 1536
        else:
            embedding = self.embedding_model.encode(text[:512])
            return embedding.tolist()
    
    async def close(self):
        """Close client connections."""
        await self.es_client.close()


class EnvironmentalRetriever(HybridRetriever):
    """Specialized retriever for environmental health queries."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Domain-specific parameters
        self.boost_sources = {
            "epa": 1.3,
            "cdc": 1.3,
            "airnow": 1.2,
            "openaq": 1.1,
            "water": 1.2
        }
        
        # Query type patterns
        self.query_patterns = {
            "real_time": ["current", "now", "today", "latest", "real-time"],
            "health": ["health", "effects", "symptoms", "exposure", "risk"],
            "regulatory": ["standard", "limit", "regulation", "guideline", "requirement"],
            "location": ["near me", "in my area", "local", "my location"]
        }
    
    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_hybrid: bool = True,
        filters: Optional[Dict[str, Any]] = None,
        alpha: float = 0.5
    ) -> List[RetrievedDocument]:
        """Enhanced retrieval with environmental context."""
        # Detect query type
        query_type = self._detect_query_type(query)
        
        # Adjust filters based on query type
        if query_type == "real_time":
            filters = filters or {}
            filters["type"] = "real_time"
            alpha = 0.3  # Favor text search for real-time
        elif query_type == "regulatory":
            alpha = 0.7  # Favor vector search for regulatory
        
        # Get base results
        results = await super().retrieve(query, top_k * 2, use_hybrid, filters, alpha)
        
        # Apply domain-specific boosting
        boosted_results = self._apply_source_boosting(results)
        
        # Re-rank by relevance and authority
        reranked_results = self._rerank_by_authority(boosted_results)
        
        return reranked_results[:top_k]
    
    def _detect_query_type(self, query: str) -> Optional[str]:
        """Detect the type of environmental query."""
        query_lower = query.lower()
        
        for query_type, patterns in self.query_patterns.items():
            for pattern in patterns:
                if pattern in query_lower:
                    return query_type
        
        return None
    
    def _apply_source_boosting(self, results: List[RetrievedDocument]) -> List[RetrievedDocument]:
        """Apply boost factors based on source authority."""
        boosted_results = []
        
        for doc in results:
            source = doc.metadata.get("source", "").lower()
            boost = 1.0
            
            for source_key, boost_factor in self.boost_sources.items():
                if source_key in source:
                    boost = boost_factor
                    break
            
            # Create boosted document
            boosted_doc = RetrievedDocument(
                text=doc.text,
                score=doc.score * boost,
                metadata=doc.metadata,
                source_type=doc.source_type
            )
            boosted_results.append(boosted_doc)
        
        return boosted_results
    
    def _rerank_by_authority(self, results: List[RetrievedDocument]) -> List[RetrievedDocument]:
        """Re-rank results considering source authority and recency."""
        for doc in results:
            # Boost recent documents
            timestamp = doc.metadata.get("timestamp", "")
            if timestamp:
                # Simple recency boost (in production, calculate actual time difference)
                doc.score *= 1.1
            
            # Boost documents with citations
            if "citation" in doc.metadata or "reference" in doc.metadata:
                doc.score *= 1.15
        
        # Sort by final score
        return sorted(results, key=lambda x: x.score, reverse=True)