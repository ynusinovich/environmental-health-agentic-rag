"""
Evaluation script for Environmental Health RAG System.
Tests retrieval quality, generation accuracy, and end-to-end performance.
"""

import asyncio
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
from datetime import datetime
import numpy as np
from numpy.linalg import norm
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import ndcg_score, precision_score, recall_score
from loguru import logger
import click
import os
import openai

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from src.agent.retriever import EnvironmentalRetriever
from src.agent.reranker import EnvironmentalHealthReranker
from src.agent.rewriter import EnvironmentalQueryRewriter
from src.agent.generator import EnvironmentalHealthGenerator


def _init_tracing():
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://phoenix:4317")
    provider = TracerProvider(resource=Resource.create({"service.name": "rag-backend"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint, insecure=True)))
    trace.set_tracer_provider(provider)


_init_tracing()
tracer = trace.get_tracer("rag.eval")

SIM_THRESHOLD = float(os.getenv("EVAL_SIM_THRESHOLD", "0.25"))


async def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Robust async wrapper around OpenAI embeddings (supports old and new SDKs).
    """
    openai.api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    res = await asyncio.to_thread(
        openai.embeddings.create,
        model=model,
        input=texts
    )

    # Normalize response to a list of items with an 'embedding'
    data = None
    if hasattr(res, "data"):
        data = res.data
    elif isinstance(res, dict) and "data" in res:
        data = res["data"]
    else:
        # pydantic model fallback
        try:
            data = res.model_dump()["data"]
        except Exception:
            raise TypeError(f"Unexpected embeddings response type: {type(res)}")

    vectors: List[List[float]] = []
    for item in data:
        if hasattr(item, "embedding"):
            vectors.append(item.embedding)
        elif isinstance(item, dict) and "embedding" in item:
            vectors.append(item["embedding"])
        else:
            try:
                vectors.append(item.model_dump()["embedding"])
            except Exception:
                raise TypeError(f"Unexpected embedding item type: {type(item)}")

    return vectors


def _doc_text_and_title(d) -> Tuple[str, str, Dict[str, Any]]:
    if isinstance(d, dict):
        text = d.get("text", "")
        md = d.get("metadata", {}) or {}
    else:
        text = getattr(d, "text", "")
        md = getattr(d, "metadata", {}) or {}
    title = md.get("title", "")
    return text, title, md


async def semantic_metrics(topics: List[str], docs: List[Any]) -> Tuple[float, float, float]:
    """
    Returns (precision, recall, ndcg) using topic→doc cosine similarity.
    Precision/Recall use binary hits by topic (max sim over any doc > threshold).
    NDCG uses per-doc relevance = max topic sim for that doc.
    """
    if not docs:
        return 0.0, 0.0, 0.0

    # Build strings to embed
    doc_texts = []
    for d in docs:
        text, title, _ = _doc_text_and_title(d)
        doc_texts.append(f"{title} {text}".strip())

    topic_vecs = await embed_texts(topics)
    doc_vecs   = await embed_texts(doc_texts)

    tv = np.array(topic_vecs, dtype=float)  # (T, D)
    dv = np.array(doc_vecs, dtype=float)  # (N, D)

    # cosine similarity
    tv_norm = tv / (np.linalg.norm(tv, axis=1, keepdims=True) + 1e-8)
    dv_norm = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-8)
    sims = tv_norm @ dv_norm.T  # (T, N)

    # topic hits: a topic is found if any doc passes the threshold
    topic_max = sims.max(axis=1)  # (T,)
    topic_hits = (topic_max > SIM_THRESHOLD).astype(float)
    relevant_found = int(topic_hits.sum())

    precision = relevant_found / min(len(docs), 5)
    recall = relevant_found / max(len(topics), 1)

    # per-doc relevance for NDCG: the best topic match for each doc
    per_doc_rel = sims.max(axis=0)  # (N,)
    ideal = np.sort(per_doc_rel)[::-1]
    ndcg = ndcg_score([ideal], [per_doc_rel]) if per_doc_rel.size else 0.0

    return float(precision), float(recall), float(ndcg)


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    metric_name: str
    value: float
    details: Dict[str, Any]
    
    def to_dict(self):
        return {
            "metric": self.metric_name,
            "value": self.value,
            "details": self.details
        }


class RAGEvaluator:
    """Comprehensive RAG system evaluator."""
    
    def __init__(self, config_path: str = None):
        """Initialize evaluator with test queries and ground truth."""
        self.config = self._load_config(config_path)
        self.results = []
        
        # Initialize components
        self._initialize_components()
        
        # Load test data
        self.test_queries = self._load_test_queries()
    
    def _load_config(self, config_path: str) -> Dict:
        """Load evaluation configuration."""
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                return json.load(f)

        # Default to service hostnames (work inside Docker); allow env overrides
        return {
            "qdrant_url": os.getenv("QDRANT_URL", "http://qdrant:6333"),
            "elasticsearch_url": os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200"),
            "ollama_url": os.getenv("OLLAMA_URL", "http://ollama:11434"),
            "collection_name": "environmental_health",
            "index_name": "environmental_health",
            "model_name": os.getenv("OLLAMA_MODEL", "mistral:7b-instruct-q4_K_M"),
        }
    
    def _initialize_components(self):
        """Initialize RAG components."""
        self.retriever = EnvironmentalRetriever(
            qdrant_url=self.config["qdrant_url"],
            elasticsearch_url=self.config["elasticsearch_url"],
            collection_name=self.config["collection_name"],
            index_name=self.config["index_name"],
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
        
        self.reranker = EnvironmentalHealthReranker()
        self.rewriter = EnvironmentalQueryRewriter(
            ollama_url=self.config["ollama_url"],
            model_name=self.config["model_name"]
        )
        self.generator = EnvironmentalHealthGenerator(
            ollama_url=self.config["ollama_url"],
            model_name=self.config["model_name"]
        )
    
    def _load_test_queries(self) -> List[Dict]:
        """Load test queries with ground truth."""
        # In production, load from file
        return [
            {
                "query": "What are the health effects of PM2.5 exposure?",
                "relevant_docs": ["respiratory effects", "cardiovascular impact", "EPA standards"],
                "expected_topics": ["breathing problems", "heart disease", "vulnerable populations"],
                "query_type": "health_effects"
            },
            {
                "query": "What is the safe AQI level for outdoor exercise?",
                "relevant_docs": ["AQI categories", "exercise guidelines", "health recommendations"],
                "expected_topics": ["AQI below 100", "moderate activity", "sensitive groups"],
                "query_type": "safety_threshold"
            },
            {
                "query": "How does water contamination affect children?",
                "relevant_docs": ["developmental effects", "lead exposure", "EPA water standards"],
                "expected_topics": ["developmental delays", "neurological effects", "drinking water limits"],
                "query_type": "vulnerable_population"
            },
            {
                "query": "What are current EPA air quality standards?",
                "relevant_docs": ["NAAQS", "pollutant limits", "regulatory framework"],
                "expected_topics": ["PM2.5 limits", "ozone standards", "monitoring requirements"],
                "query_type": "regulatory"
            },
            {
                "query": "Is it safe to drink tap water with high chlorine?",
                "relevant_docs": ["chlorine levels", "water treatment", "health effects"],
                "expected_topics": ["MCL limits", "taste and odor", "disinfection byproducts"],
                "query_type": "water_safety"
            }
        ]
    
    async def evaluate_retrieval(self) -> List[EvaluationResult]:
        """Evaluate retrieval performance."""
        logger.info("Evaluating retrieval performance...")
        results = []
        
        # Test different retrieval strategies
        strategies = [
            ("vector_only", {"use_hybrid": False, "alpha": 1.0}),
            ("text_only", {"use_hybrid": True, "alpha": 0.0}),
            ("hybrid_balanced", {"use_hybrid": True, "alpha": 0.5}),
            ("hybrid_vector_heavy", {"use_hybrid": True, "alpha": 0.7}),
        ]
        
        for strategy_name, strategy_params in strategies:
            precision_scores = []
            recall_scores = []
            ndcg_scores = []
            latencies = []
            
            for test_case in self.test_queries:
                start_time = time.time()

                with tracer.start_as_current_span("retrieval", attributes={
                    "query": test_case["query"],
                    "strategy": strategy_name,
                    "alpha": strategy_params.get("alpha", None),
                    "use_hybrid": strategy_params.get("use_hybrid", False),
                    "top_k": 5,
                }):
                    docs = await self.retriever.retrieve(
                        query=test_case["query"],
                        top_k=5,
                        **strategy_params
                    )
                    # log a few top results
                    for i, d in enumerate(docs[:5]):
                        trace.get_current_span().set_attribute(f"doc.{i}.title", d.metadata.get("title",""))
                        trace.get_current_span().set_attribute(f"doc.{i}.source", d.metadata.get("source",""))
                        trace.get_current_span().set_attribute(f"doc.{i}.score", float(d.score or 0))
                
                if docs:
                    logger.debug(
                        f"[{strategy_name}] '{test_case['query']}' -> {len(docs)} docs; "
                        f"top title/source: {docs[0].metadata.get('title')} / {docs[0].metadata.get('source')}"
                    )
                else:
                    logger.debug(f"[{strategy_name}] '{test_case['query']}' -> 0 docs")

                latency = time.time() - start_time
                latencies.append(latency)
                
                # Semantic scoring
                p, r, nd = await semantic_metrics(test_case["relevant_docs"], docs)
                precision_scores.append(p)
                recall_scores.append(r)
                ndcg_scores.append(nd)
            
            # Average metrics
            result = EvaluationResult(
                metric_name=f"retrieval_{strategy_name}",
                value=np.mean(precision_scores),
                details={
                    "precision": np.mean(precision_scores),
                    "recall": np.mean(recall_scores),
                    "ndcg": np.mean(ndcg_scores) if ndcg_scores else 0,
                    "avg_latency_ms": np.mean(latencies) * 1000,
                    "strategy": strategy_params
                }
            )
            results.append(result)
            logger.info(f"{strategy_name}: P@5={result.details['precision']:.3f}, "
                       f"R@5={result.details['recall']:.3f}, "
                       f"NDCG={result.details['ndcg']:.3f}")
        
        return results
    
    async def evaluate_reranking(self) -> List[EvaluationResult]:
        """Evaluate reranking impact."""
        logger.info("Evaluating reranking performance...")
        results = []
        
        # Compare with and without reranking
        for use_reranking in [False, True]:
            precision_scores = []
            ndcg_scores = []
            latencies = []
            
            for test_case in self.test_queries:
                start_time = time.time()
                
                with tracer.start_as_current_span("rerank", attributes={"use_reranking": use_reranking}):
                    # Retrieve documents
                    docs = await self.retriever.retrieve(
                        query=test_case["query"],
                        top_k=10,
                        use_hybrid=True
                    )
                
                    # Convert to dict format for reranker
                    doc_dicts = [
                        {"text": doc.text, "score": doc.score, "metadata": doc.metadata}
                        for doc in docs
                    ]
                    
                    # Baseline (no rerank) is first 5 retrieved
                    baseline_docs = doc_dicts[:5]
                    bp, br, _ = await semantic_metrics(test_case["relevant_docs"], baseline_docs)

                    if use_reranking:
                        # Reranked top 5
                        final_docs = self.reranker.rerank(
                            query=test_case["query"],
                            documents=doc_dicts,
                            top_k=5
                        )
                    else:
                        final_docs = baseline_docs
                    
                    latency = time.time() - start_time
                    latencies.append(latency)

                    if not final_docs:
                        precision_scores.append(0.0)
                        continue
                    
                    # Compute semantic precision on the final set
                    fp, _, _ = await semantic_metrics(test_case["relevant_docs"], final_docs)
                    precision_scores.append(fp)

                    trace.get_current_span().set_attribute("precision@5", float(fp))
            
            result = EvaluationResult(
                metric_name=f"reranking_{'enabled' if use_reranking else 'disabled'}",
                value=np.mean(precision_scores),
                details={
                    "precision": np.mean(precision_scores),
                    "avg_latency_ms": np.mean(latencies) * 1000,
                    "reranking": use_reranking
                }
            )
            results.append(result)
            logger.info(f"Reranking {use_reranking}: P@5={result.details['precision']:.3f}")
        
        return results
    
    async def evaluate_query_rewriting(self) -> List[EvaluationResult]:
        """Evaluate query rewriting effectiveness."""
        logger.info("Evaluating query rewriting...")
        results = []
        
        strategies = ["expand", "decompose", "stepback", "hybrid"]
        
        for strategy in strategies:
            improved_count = 0
            total_delta = 0.0

            for test_case in self.test_queries:
                # original retrieval
                K = int(os.getenv("EVAL_REWRITE_K", "15"))
                orig_docs = await self.retriever.retrieve(query=test_case["query"], top_k=K, use_hybrid=True)
                op, orc, _ = await semantic_metrics(test_case["relevant_docs"], orig_docs)

                with tracer.start_as_current_span("rewrite", attributes={"strategy": strategy}):
                    rewritten = await self.rewriter.rewrite(query=test_case["query"], strategy=strategy)
                    variants = (rewritten.variants or [rewritten.rewritten])

                    # Keep spans useful
                    span = trace.get_current_span()
                    span.set_attribute("original", test_case["query"])
                    span.set_attribute("variants.count", len(variants))
                    # log up to 4 variants
                    for i, v in enumerate(variants[:4]):
                        span.set_attribute(f"variant.{i}", v)

                    # Fan-out retrieval per-variant, then merge + rerank
                    K      = int(os.getenv("EVAL_REWRITE_K", "15"))
                    FANOUT = int(os.getenv("EVAL_REWRITE_FANOUT", "4"))
                    queries = variants[:FANOUT]
                    per_q_k = max(3, K // max(1, len(queries)))

                    merged_docs = []
                    for qv in queries:
                        merged_docs.extend(await self.retriever.retrieve(query=qv, top_k=per_q_k, use_hybrid=True))

                    # Deduplicate (source+title+text head)
                    seen = set()
                    unique = []
                    for d in merged_docs:
                        key = (d.metadata.get("source"), d.metadata.get("title"), hash((d.text or "")[:256]))
                        if key in seen:
                            continue
                        seen.add(key)
                        unique.append(d)

                    doc_dicts = [{"text": d.text, "score": d.score, "metadata": d.metadata} for d in unique]
                    reranked  = self.reranker.rerank(query=test_case["query"], documents=doc_dicts, top_k=K)

                    rp, rrc, _ = await semantic_metrics(test_case["relevant_docs"], reranked)
                    span.set_attribute("recall.delta", float(rrc - orc))
                    span.set_attribute("docs.unique", len(unique))
                    span.set_attribute("docs.final_k", len(reranked))

            result = EvaluationResult(
                metric_name=f"rewriting_{strategy}",
                value=improved_count / len(self.test_queries),
                details={
                    "improvement_rate": improved_count / len(self.test_queries),
                    "avg_recall_delta": total_delta / len(self.test_queries),
                    "strategy": strategy
                }
            )
            results.append(result)
            logger.info(f"Rewriting {strategy}: Improvement={result.value:.3f}")
        
        return results
    
    async def evaluate_generation(self) -> List[EvaluationResult]:
        """Evaluate response generation quality."""
        logger.info("Evaluating generation quality...")
        results = []
        
        hallucination_count = 0
        incomplete_count = 0
        total_confidence = 0
        generation_times = []
        
        for test_case in self.test_queries:
            # Get context
            docs = await self.retriever.retrieve(
                query=test_case["query"],
                top_k=5,
                use_hybrid=True
            )
            
            context = [
                {"text": doc.text, "metadata": doc.metadata}
                for doc in docs
            ]
            
            # Generate response
            start_time = time.time()
            with tracer.start_as_current_span("generate", attributes={"query": test_case["query"]}):
                response = await self.generator.generate_with_citations(
                    query=test_case["query"],
                    context=context
                )
                generation_time = time.time() - start_time
                generation_times.append(generation_time)
                
                # Check for hallucination (claims not in context)
                # Simplified check - in production, use LLM-as-judge
                context_text = " ".join([doc.text.lower() for doc in docs])
                answer_lower = response.answer.lower()
                
                # Check if answer contains unsupported claims
                unsupported_keywords = ["guaranteed", "always", "never", "cure"]
                if any(keyword in answer_lower and keyword not in context_text 
                    for keyword in unsupported_keywords):
                    hallucination_count += 1
                
                # Check if answer addresses all expected topics
                topics_covered = sum(
                    1 for topic in test_case["expected_topics"]
                    if topic.lower() in answer_lower
                )
                if topics_covered < len(test_case["expected_topics"]) / 2:
                    incomplete_count += 1
                
                total_confidence += response.confidence
                trace.get_current_span().set_attribute("confidence", float(response.confidence or 0))
        
        result = EvaluationResult(
            metric_name="generation_quality",
            value=1 - (hallucination_count / len(self.test_queries)),
            details={
                "hallucination_rate": hallucination_count / len(self.test_queries),
                "incomplete_rate": incomplete_count / len(self.test_queries),
                "avg_confidence": total_confidence / len(self.test_queries),
                "avg_generation_time": np.mean(generation_times)
            }
        )
        results.append(result)
        logger.info(f"Generation: Hallucination={result.details['hallucination_rate']:.3f}, "
                   f"Confidence={result.details['avg_confidence']:.3f}")
        
        return results
    
    async def evaluate_end_to_end(self) -> List[EvaluationResult]:
        """Evaluate complete pipeline performance."""
        logger.info("Evaluating end-to-end performance...")
        results = []
        
        response_times = []
        success_count = 0
        
        for test_case in self.test_queries:
            start_time = time.time()
            
            try:
                # Complete pipeline
                # 1. Rewrite
                rewritten = await self.rewriter.rewrite(test_case["query"])
                
                # 2. Retrieve
                docs = await self.retriever.retrieve(
                    query=rewritten.rewritten,
                    top_k=10,
                    use_hybrid=True
                )
                
                # 3. Rerank
                doc_dicts = [
                    {"text": doc.text, "score": doc.score, "metadata": doc.metadata}
                    for doc in docs
                ]
                reranked = self.reranker.rerank(
                    query=test_case["query"],
                    documents=doc_dicts,
                    top_k=5
                )
                
                # 4. Generate
                context = [
                    {"text": doc.text, "metadata": doc.metadata}
                    for doc in reranked
                ]
                response = await self.generator.generate(
                    query=test_case["query"],
                    context=context
                )
                
                # Check success
                if response.answer and len(response.answer) > 50:
                    success_count += 1
                
                response_time = time.time() - start_time
                response_times.append(response_time)
                
            except Exception as e:
                logger.error(f"Pipeline error: {e}")
                response_times.append(float('inf'))
        
        result = EvaluationResult(
            metric_name="end_to_end",
            value=success_count / len(self.test_queries),
            details={
                "success_rate": success_count / len(self.test_queries),
                "avg_response_time": np.mean([t for t in response_times if t != float('inf')]),
                "p95_response_time": np.percentile([t for t in response_times if t != float('inf')], 95)
            }
        )
        results.append(result)
        logger.info(f"E2E Success Rate={result.value:.3f}, "
                   f"Avg Time={result.details['avg_response_time']:.2f}s")
        
        return results
    
    async def run_full_evaluation(self) -> Dict[str, Any]:
        """Run complete evaluation suite."""
        logger.info("=" * 50)
        logger.info("Starting RAG System Evaluation")
        logger.info("=" * 50)
        
        all_results = []
        
        try:
            # Run all evaluations
            all_results.extend(await self.evaluate_retrieval())
            all_results.extend(await self.evaluate_reranking())
            all_results.extend(await self.evaluate_query_rewriting())
            all_results.extend(await self.evaluate_generation())
            all_results.extend(await self.evaluate_end_to_end())
            
            # Compile results
            evaluation_report = {
                "timestamp": datetime.now().isoformat(),
                "config": self.config,
                "results": [r.to_dict() for r in all_results],
                "summary": self._generate_summary(all_results)
            }
            
            # Save results
            output_path = Path("evaluation/results")
            output_path.mkdir(parents=True, exist_ok=True)
            
            filename = output_path / f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, "w") as f:
                json.dump(evaluation_report, f, indent=2)
            
            logger.info(f"Results saved to {filename}")
            
            # Print summary
            self._print_summary(evaluation_report["summary"])
            
            return evaluation_report
        
        finally:
            try:
                await self.retriever.close()
            except Exception as e:
                logger.debug(f"Error closing retriever: {e}")
    
    def _generate_summary(self, results: List[EvaluationResult]) -> Dict[str, Any]:
        """Generate evaluation summary."""
        summary = {
            "retrieval": {},
            "reranking": {},
            "rewriting": {},
            "generation": {},
            "end_to_end": {}
        }
        
        for result in results:
            category = result.metric_name.split("_")[0]
            if category in summary:
                summary[category][result.metric_name] = {
                    "value": result.value,
                    "details": result.details
                }
        
        # Calculate overall score
        scores = [r.value for r in results if not np.isnan(r.value)]
        summary["overall_score"] = np.mean(scores) if scores else 0
        
        return summary
    
    def _print_summary(self, summary: Dict[str, Any]):
        """Print evaluation summary."""
        logger.info("=" * 50)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 50)
        
        logger.info(f"Overall Score: {summary['overall_score']:.3f}")
        logger.info("")
        
        for category, metrics in summary.items():
            if category != "overall_score" and metrics:
                logger.info(f"{category.upper()}:")
                for metric_name, data in metrics.items():
                    logger.info(f"  {metric_name}: {data['value']:.3f}")
                logger.info("")


@click.command()
@click.option("--config", default=None, help="Path to evaluation config file")
@click.option("--output", default="evaluation/results", help="Output directory for results")
def main(config: str, output: str):
    """Run RAG system evaluation."""
    evaluator = RAGEvaluator(config_path=config)
    asyncio.run(evaluator.run_full_evaluation())


if __name__ == "__main__":
    main()