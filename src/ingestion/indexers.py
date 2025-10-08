"""
Indexers for storing documents in vector and text search engines.
Handles Qdrant (vector) and Elasticsearch (BM25) indexing.
"""

import uuid
import asyncio
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    CollectionInfo,
    SparseVector, NamedSparseVector,
    SparseVectorParams, SparseIndexParams,
    Modifier
)
from elasticsearch import AsyncElasticsearch
import elasticsearch
from sentence_transformers import SentenceTransformer
import openai
from openai import AsyncOpenAI
from loguru import logger
import tiktoken


class VectorIndexer:
    """Indexer for Qdrant vector database."""
    
    def __init__(
        self,
        qdrant_url: str,
        collection_name: str,
        openai_api_key: str = None,
        embedding_model: str = "text-embedding-3-small",
        dimension: int = 1536
    ):
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        self.dimension = dimension
        
        # Initialize embedding model
        if openai_api_key:
            openai.api_key = openai_api_key
            self.embedding_model = embedding_model
            self.use_openai = True
        else:
            # Fallback to local model
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            self.dimension = 384  # MiniLM dimension
            self.use_openai = False
            logger.warning("Using local embedding model (all-MiniLM-L6-v2)")
    
    async def initialize(self):
        """Initialize the collection with hybrid search support."""
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            exists = any(c.name == self.collection_name for c in collections)
            
            if not exists:
                logger.info(f"Creating Qdrant collection: {self.collection_name}")
                
                # Create collection with dense and sparse vectors
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.dimension,
                        distance=Distance.COSINE
                    ),
                    sparse_vectors_config={
                        "text": SparseVectorParams(
                            index=SparseIndexParams(
                                on_disk=False,
                            ),
                            modifier=Modifier.IDF  # Use IDF for better keyword matching
                        )
                    }
                )
                logger.info(f"Collection {self.collection_name} created successfully")
            else:
                logger.info(f"Collection {self.collection_name} already exists")
        
        except Exception as e:
            logger.error(f"Error initializing Qdrant collection: {e}")
            raise
    
    async def clear_collection(self):
        """Clear all data from the collection."""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Cleared collection: {self.collection_name}")
        except Exception as e:
            logger.warning(f"Error clearing collection: {e}")
    
    async def index_batch(self, documents: List[Dict[str, Any]]):
        """Index a batch of documents."""
        points = []
        
        for doc in documents:
            try:
                # Generate embeddings
                embedding = await self._get_embedding(doc["text"])
                
                # Generate sparse vector for keyword search
                sparse_vector = self._generate_sparse_vector(doc["text"])
                
                # Create point - use simple vector, not named vectors
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,  # Simple vector, not named
                    payload={
                        "text": doc["text"],
                        "id": doc.get("id", ""),
                        **doc.get("metadata", {})
                    }
                )
                
                points.append(point)
                
            except Exception as e:
                logger.error(f"Error processing document: {e}")
                continue
        
        if points:
            try:
                # Upload points in batches
                batch_size = 100
                for i in range(0, len(points), batch_size):
                    batch = points[i:i+batch_size]
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=batch
                    )
                logger.info(f"Indexed {len(points)} documents to Qdrant")
            except Exception as e:
                logger.error(f"Error uploading to Qdrant: {e}")
    
    async def _get_embedding(self, text: str) -> List[float]:
        """Generate embedding for text."""
        if self.use_openai:
            try:
                client = AsyncOpenAI(api_key=openai.api_key)
                response = await client.embeddings.create(model=self.embedding_model, input=text)
                return response.data[0].embedding
            except Exception as e:
                logger.error(f"OpenAI embedding error: {e}")
                # Fallback to zeros
                return [0.0] * self.dimension
        else:
            # Use local model
            embedding = self.embedding_model.encode(text[:512])  # Truncate for local model
            return embedding.tolist()
    
    def _generate_sparse_vector(self, text: str) -> Optional[SparseVector]:
        """Generate sparse vector for keyword search."""
        try:
            # Simple TF-IDF like sparse vector
            # In production, use a proper sparse encoder
            words = text.lower().split()
            word_freq = {}
            
            for word in words:
                if len(word) > 2:  # Skip short words
                    word_freq[hash(word) % 10000] = word_freq.get(hash(word) % 10000, 0) + 1
            
            if word_freq:
                indices = list(word_freq.keys())
                values = [float(v) for v in word_freq.values()]
                
                # Normalize
                max_val = max(values) if values else 1.0
                values = [v / max_val for v in values]
                
                return SparseVector(
                    indices=indices,
                    values=values
                )
            
            return None
            
        except Exception as e:
            logger.error(f"Error generating sparse vector: {e}")
            return None
        
    def close(self):
        self.client.close()


class TextIndexer:
    """Indexer for Elasticsearch text search."""
    
    def __init__(self, elasticsearch_url: str, index_name: str):
        self.client = AsyncElasticsearch(
            [elasticsearch_url],
            verify_certs=False,
            ssl_show_warn=False,
            basic_auth=None  # No auth for local development
        )
        self.index_name = index_name
    
    async def initialize(self):
        """Initialize the Elasticsearch index."""
        try:
            # Check if index exists
            try:
                exists = await self.client.indices.exists(index=self.index_name, allow_no_indices=True)
            except elasticsearch.BadRequestError:
                exists = False  # Treat 400 as "index does not exist"
            
            if not exists:
                logger.info(f"Creating Elasticsearch index: {self.index_name}")
                
                # Create index with custom analyzer for environmental terms
                settings = {
                    "settings": {
                        "number_of_shards": 1,
                        "number_of_replicas": 0
                    },
                    "mappings": {
                        "dynamic": True,
                        "properties": {
                            "id": {"type": "keyword"},
                            "text": {"type": "text"},
                            "metadata": {
                                "type": "object",
                                "enabled": True,
                                "properties": {
                                    "source": {"type": "keyword"},
                                    "type": {"type": "keyword"},
                                    "timestamp": {"type": "date", "ignore_malformed": True},
                                    "city": {"type": "keyword"},
                                    "state": {"type": "keyword"},
                                    "StateCode": {"type": "keyword"},
                                    "site_id": {"type": "keyword"},
                                    "overall_aqi": {"type": "integer"},
                                    "overall_category": {"type": "keyword"}
                                    # NOTE: we leave metadata.latest/* dynamic so new params work automatically
                                },
                            },
                        },
                    }
                }
                        
                await self.client.indices.create(
                    index=self.index_name,
                    settings=settings.get("settings"),
                    mappings=settings.get("mappings")
                )
                logger.info(f"Index {self.index_name} created successfully")
            else:
                logger.info(f"Index {self.index_name} already exists")
                
        except Exception as e:
            logger.error(f"Error initializing Elasticsearch index: {e}")
            logger.error(f"Full error details: {repr(e)}")
            if hasattr(e, 'body'):
                logger.error(f"Error body: {e.body}")
            raise
    
    async def clear_index(self):
        """Clear all data from the index."""
        try:
            await self.client.indices.delete(index=self.index_name)
            logger.info(f"Cleared index: {self.index_name}")
        except Exception as e:
            logger.warning(f"Error clearing index: {e}")
    
    async def index_batch(self, documents: List[Dict[str, Any]]):
        """Index a batch of documents."""
        operations = []
        
        for doc in documents:
            # Prepare document for indexing
            es_doc = {
                "text": doc["text"],
                "id": doc.get("id", str(uuid.uuid4())),
                "timestamp": datetime.now().isoformat(),
                **doc.get("metadata", {})
            }
            
            # Add to bulk operations
            operations.append({"index": {"_index": self.index_name}})
            operations.append(es_doc)
        
        if operations:
            try:
                # Bulk index
                response = await self.client.bulk(body=operations)
                
                if not response.get("errors"):
                    logger.info(f"Indexed {len(documents)} documents to Elasticsearch")
                else:
                    errors = [item for item in response["items"] if "error" in item.get("index", {})]
                    logger.error(f"Elasticsearch bulk index had {len(errors)} errors")
                    
            except Exception as e:
                logger.error(f"Error uploading to Elasticsearch: {e}")
    
    async def search(self, query: str, size: int = 10) -> List[Dict[str, Any]]:
        """Search documents using BM25."""
        try:
            response = await self.client.search(
                index=self.index_name,
                query={
                    "multi_match": {
                        "query": query,
                        "fields": ["text^2", "metadata.title", "metadata.description"],
                        "type": "best_fields"
                    }
                },
                size=size
            )
            
            results = []
            for hit in response["hits"]["hits"]:
                results.append({
                    "text": hit["_source"]["text"],
                    "score": hit["_score"],
                    "metadata": hit["_source"].get("metadata", {})
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching Elasticsearch: {e}")
            return []
    
    async def close(self):
        """Close the Elasticsearch client."""
        await self.client.close()


class HybridIndexer:
    """Unified indexer for both vector and text search."""
    
    def __init__(
        self,
        qdrant_url: str,
        elasticsearch_url: str,
        collection_name: str,
        index_name: str,
        openai_api_key: str = None
    ):
        self.vector_indexer = VectorIndexer(qdrant_url, collection_name, openai_api_key)
        self.text_indexer = TextIndexer(elasticsearch_url, index_name)
    
    async def initialize(self):
        """Initialize both indexers."""
        await self.vector_indexer.initialize()
        await self.text_indexer.initialize()
    
    async def index_batch(self, documents: List[Dict[str, Any]]):
        """Index documents to both stores."""
        results = await asyncio.gather(
            self.vector_indexer.index_batch(documents),
            self.text_indexer.index_batch(documents),
            return_exceptions=True
        )
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"Indexing error: {r}")
    
    async def clear_all(self):
        """Clear both stores."""
        await self.vector_indexer.clear_collection()
        await self.text_indexer.clear_index()