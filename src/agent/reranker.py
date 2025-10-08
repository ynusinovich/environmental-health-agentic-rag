"""
Document reranking module using cross-encoders and domain-specific scoring.
Implements FlashRank and custom environmental health reranking.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from flashrank import Ranker, RerankRequest
from sentence_transformers import CrossEncoder
import torch
from loguru import logger


@dataclass
class RankedDocument:
    """Document with reranking score."""
    text: str
    original_score: float
    rerank_score: float
    metadata: Dict[str, Any]
    explanation: Optional[str] = None
    
    @property
    def final_score(self) -> float:
        """Combined score using weighted average."""
        return 0.3 * self.original_score + 0.7 * self.rerank_score


class DocumentReranker:
    """Base document reranker using cross-encoder models."""
    
    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        use_flashrank: bool = True,
        device: str = None
    ):
        self.use_flashrank = use_flashrank
        
        if use_flashrank:
            try:
                # Initialize FlashRank (lightweight, fast)
                self.ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
                logger.info("Using FlashRank for reranking")
            except Exception as e:
                logger.warning(f"FlashRank initialization failed: {e}, falling back to cross-encoder")
                self.use_flashrank = False
        
        if not self.use_flashrank:
            # Fallback to sentence-transformers cross-encoder
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            self.model = CrossEncoder(model_name, device=device)
            logger.info(f"Using CrossEncoder on {device}")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[RankedDocument]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: Search query
            documents: List of documents with 'text' and optional 'score' fields
            top_k: Return only top-k documents
        """
        if not documents:
            return []
        
        if self.use_flashrank:
            return self._rerank_flashrank(query, documents, top_k)
        else:
            return self._rerank_crossencoder(query, documents, top_k)
        
    def _rerank_flashrank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[RankedDocument]:
        """Rerank using FlashRank with stable mapping to original docs."""
        try:
            # Tag each passage with its original index so we can recover metadata/scores.
            passages = []
            for i, doc in enumerate(documents):
                passages.append({
                    "text": doc.get("text", ""),
                    "meta": {**doc.get("metadata", {}), "__idx__": i}
                })

            rerank_req = RerankRequest(query=query, passages=passages)
            results = self.ranker.rerank(rerank_req)  # results are sorted by score

            ranked_docs: List[RankedDocument] = []
            for r in results:
                meta = r.get("meta", {}) or {}
                idx = meta.get("__idx__")
                if idx is None or idx >= len(documents):
                    # Fallback if meta missing
                    original_score = 0.0
                    original_meta = meta
                else:
                    original_score = documents[idx].get("score", 0.0)
                    original_meta = documents[idx].get("metadata", {})

                ranked_docs.append(RankedDocument(
                    text=r.get("text", ""),
                    original_score=float(original_score),
                    rerank_score=float(r.get("score", 0.0)),
                    metadata=original_meta
                ))

            if top_k:
                ranked_docs = ranked_docs[:top_k]
            return ranked_docs

        except Exception as e:
            logger.error(f"FlashRank error: {e}")
            docs_to_process = documents[:top_k] if top_k else documents
            return [
                RankedDocument(
                    text=doc.get("text", ""),
                    original_score=doc.get("score", 0.0),
                    rerank_score=doc.get("score", 0.0),
                    metadata=doc.get("metadata", {})
                )
                for doc in docs_to_process
            ]
    
    def _rerank_crossencoder(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None
    ) -> List[RankedDocument]:
        """Rerank using sentence-transformers cross-encoder."""
        try:
            # Prepare query-document pairs
            pairs = [(query, doc.get("text", "")) for doc in documents]
            
            # Get scores from cross-encoder
            scores = self.model.predict(pairs)
            
            # Create RankedDocument objects
            ranked_docs = []
            for i, (doc, score) in enumerate(zip(documents, scores)):
                ranked_doc = RankedDocument(
                    text=doc.get("text", ""),
                    original_score=doc.get("score", 0.0),
                    rerank_score=float(score),
                    metadata=doc.get("metadata", {})
                )
                ranked_docs.append(ranked_doc)
            
            # Sort by rerank score
            ranked_docs.sort(key=lambda x: x.rerank_score, reverse=True)
            
            if top_k:
                ranked_docs = ranked_docs[:top_k]
            
            return ranked_docs
            
        except Exception as e:
            logger.error(f"CrossEncoder error: {e}")
            docs_to_process = documents[:top_k] if top_k else documents
            return [
                RankedDocument(
                    text=doc.get("text", ""),
                    original_score=doc.get("score", 0.0),
                    rerank_score=doc.get("score", 0.0),
                    metadata=doc.get("metadata", {})
                )
                for doc in docs_to_process
            ]


class EnvironmentalHealthReranker(DocumentReranker):
    """Specialized reranker for environmental health content."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Environmental health scoring factors
        self.scoring_factors = {
            "authoritative_sources": {
                "epa": 1.5,
                "cdc": 1.5,
                "who": 1.4,
                "niehs": 1.3,
                "peer_reviewed": 1.3
            },
            "content_types": {
                "regulation": 1.2,
                "health_guideline": 1.3,
                "scientific_study": 1.2,
                "real_time_data": 1.1
            },
            "health_keywords": [
                "exposure", "health effects", "symptoms", "risk assessment",
                "vulnerable populations", "children", "elderly", "chronic",
                "acute", "carcinogenic", "respiratory", "cardiovascular"
            ],
            "environmental_keywords": [
                "air quality", "water quality", "pollution", "contamination",
                "emissions", "particulate matter", "ozone", "lead", "mercury",
                "pesticides", "chemicals", "toxins"
            ]
        }
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        consider_health_relevance: bool = True
    ) -> List[RankedDocument]:
        """
        Enhanced reranking with environmental health considerations.
        
        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of top documents to return
            consider_health_relevance: Apply health-specific scoring
        """
        # Get base reranking
        ranked_docs = super().rerank(query, documents, top_k=None)
        
        if consider_health_relevance:
            # Apply environmental health scoring
            ranked_docs = self._apply_health_scoring(ranked_docs, query)
        
        # Final sorting by combined score
        ranked_docs.sort(key=lambda x: x.final_score, reverse=True)
        
        if top_k:
            ranked_docs = ranked_docs[:top_k]
        
        return ranked_docs
    
    def _apply_health_scoring(
        self,
        documents: List[RankedDocument],
        query: str
    ) -> List[RankedDocument]:
        """Apply environmental health-specific scoring adjustments."""
        query_lower = query.lower()
        
        for doc in documents:
            boost_factor = 1.0
            explanation_parts = []
            
            # Check source authority
            source = doc.metadata.get("source", "").lower()
            for auth_source, boost in self.scoring_factors["authoritative_sources"].items():
                if auth_source in source:
                    boost_factor *= boost
                    explanation_parts.append(f"Authoritative source: {auth_source}")
                    break
            
            # Check content type
            content_type = doc.metadata.get("type", "").lower()
            for ctype, boost in self.scoring_factors["content_types"].items():
                if ctype in content_type:
                    boost_factor *= boost
                    explanation_parts.append(f"Content type: {ctype}")
                    break
            
            # Check for health keywords
            text_lower = doc.text.lower()
            health_keyword_count = sum(
                1 for keyword in self.scoring_factors["health_keywords"]
                if keyword in text_lower
            )
            if health_keyword_count > 0:
                boost_factor *= (1 + 0.05 * min(health_keyword_count, 5))
                explanation_parts.append(f"Health keywords: {health_keyword_count}")
            
            # Check for environmental keywords
            env_keyword_count = sum(
                1 for keyword in self.scoring_factors["environmental_keywords"]
                if keyword in text_lower
            )
            if env_keyword_count > 0:
                boost_factor *= (1 + 0.05 * min(env_keyword_count, 5))
                explanation_parts.append(f"Environmental keywords: {env_keyword_count}")
            
            # Check query-specific relevance
            if "real-time" in query_lower or "current" in query_lower:
                if doc.metadata.get("type") == "real_time":
                    boost_factor *= 1.5
                    explanation_parts.append("Real-time data match")
            
            if "regulation" in query_lower or "standard" in query_lower:
                if "regulation" in content_type or "standard" in text_lower:
                    boost_factor *= 1.4
                    explanation_parts.append("Regulatory content match")
            
            # Apply boost to rerank score
            doc.rerank_score *= boost_factor
            
            # Add explanation
            if explanation_parts:
                doc.explanation = " | ".join(explanation_parts)
        
        return documents


class ListwiseReranker:
    """Listwise reranker for considering document relationships."""
    
    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2"):
        self.cross_encoder = CrossEncoder(model_name)
    
    def rerank_listwise(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 10,
        diversity_weight: float = 0.2
    ) -> List[RankedDocument]:
        """
        Rerank considering both relevance and diversity.
        
        Args:
            query: Search query
            documents: Documents to rerank
            top_k: Number of results
            diversity_weight: Weight for diversity (0-1)
        """
        if not documents:
            return []
        
        # Get relevance scores
        pairs = [(query, doc.get("text", "")) for doc in documents]
        relevance_scores = self.cross_encoder.predict(pairs)
        
        # Normalize scores
        relevance_scores = (relevance_scores - np.min(relevance_scores)) / (
            np.max(relevance_scores) - np.min(relevance_scores) + 1e-10
        )
        
        # MMR-style diverse ranking
        selected_docs = []
        selected_indices = set()
        
        while len(selected_docs) < min(top_k, len(documents)):
            best_score = -float('inf')
            best_idx = -1
            
            for i, doc in enumerate(documents):
                if i in selected_indices:
                    continue
                
                # Relevance component
                rel_score = relevance_scores[i]
                
                # Diversity component (simplified - based on source diversity)
                div_score = 1.0
                if selected_docs:
                    # Penalize if same source already selected
                    for selected in selected_docs:
                        if doc.get("metadata", {}).get("source") == selected.metadata.get("source"):
                            div_score *= 0.5
                
                # Combined score
                combined_score = (1 - diversity_weight) * rel_score + diversity_weight * div_score
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_idx = i
            
            if best_idx >= 0:
                selected_indices.add(best_idx)
                ranked_doc = RankedDocument(
                    text=documents[best_idx].get("text", ""),
                    original_score=documents[best_idx].get("score", 0.0),
                    rerank_score=float(relevance_scores[best_idx]),
                    metadata=documents[best_idx].get("metadata", {}),
                    explanation=f"Relevance: {relevance_scores[best_idx]:.3f}"
                )
                selected_docs.append(ranked_doc)
        
        return selected_docs