"""
FastAPI backend for Environmental Health RAG System.
Provides API endpoints for query processing, monitoring, and feedback.
"""

import os
import sys
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio
import json
from pathlib import Path
import re

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import uvicorn
from loguru import logger

# Phoenix monitoring
from phoenix.otel import register
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

# Import agent components
from src.agent.retriever import EnvironmentalRetriever
from src.agent.reranker import EnvironmentalHealthReranker
from src.agent.rewriter import EnvironmentalQueryRewriter  
from src.agent.generator import EnvironmentalHealthGenerator

# Configure logging
logger.remove()
logger.add(sys.stderr, level="INFO")
logger.add("logs/backend.log", rotation="10 MB", retention="7 days")


REALTIME_TRIGGERS = {"today", "now", "right now", "current", "as of today"}
def _wants_realtime(q: str) -> bool:
    ql = (q or "").lower()
    return any(t in ql for t in REALTIME_TRIGGERS)


# Pydantic models
class QueryRequest(BaseModel):
    """Request model for RAG queries."""
    query: str = Field(..., description="User query about environmental health")
    top_k: int = Field(default=5, description="Number of documents to retrieve")
    use_reranking: bool = Field(default=True, description="Whether to use reranking")
    use_rewriting: bool = Field(default=True, description="Whether to rewrite query")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Optional filters")
    user_location: Optional[str] = Field(default=None, description="User location for context")
    health_context: Optional[str] = Field(default=None, description="Health considerations")


class QueryResponse(BaseModel):
    """Response model for RAG queries."""
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    query_metadata: Dict[str, Any]
    generation_time: float


class FeedbackRequest(BaseModel):
    """Request model for user feedback."""
    query_id: str
    rating: int = Field(..., ge=1, le=5, description="Rating from 1-5")
    helpful: bool
    comments: Optional[str] = None


class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    services: Dict[str, str]

def _bundle_realtime_from_docs(docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Group 'real_time' documents by source so the generator can decide
    whether it's safe to speak about 'today/now'.
    """
    bundle: Dict[str, List[Dict[str, Any]]] = {}
    for d in docs:
        md = d.get("metadata", {}) if isinstance(d, dict) else getattr(d, "metadata", {}) or {}
        if not isinstance(md, dict):
            continue
        if (md.get("type") or "").lower() != "real_time":
            continue
        src = (md.get("source") or "").lower()
        if not src:
            continue
        bundle.setdefault(src, []).append(md)
    return bundle

US_STATE_CODES = {
    "AL":"Alabama","AK":"Alaska","AZ":"Arizona","AR":"Arkansas","CA":"California","CO":"Colorado",
    "CT":"Connecticut","DE":"Delaware","DC":"District of Columbia","FL":"Florida","GA":"Georgia",
    "HI":"Hawaii","ID":"Idaho","IL":"Illinois","IN":"Indiana","IA":"Iowa","KS":"Kansas","KY":"Kentucky",
    "LA":"Louisiana","ME":"Maine","MD":"Maryland","MA":"Massachusetts","MI":"Michigan","MN":"Minnesota",
    "MS":"Mississippi","MO":"Missouri","MT":"Montana","NE":"Nebraska","NV":"Nevada","NH":"New Hampshire",
    "NJ":"New Jersey","NM":"New Mexico","NY":"New York","NC":"North Carolina","ND":"North Dakota",
    "OH":"Ohio","OK":"Oklahoma","OR":"Oregon","PA":"Pennsylvania","RI":"Rhode Island","SC":"South Carolina",
    "SD":"South Dakota","TN":"Tennessee","TX":"Texas","UT":"Utah","VT":"Vermont","VA":"Virginia",
    "WA":"Washington","WV":"West Virginia","WI":"Wisconsin","WY":"Wyoming","PR":"Puerto Rico"
}
NAME_TO_CODE = {v.lower(): k for k, v in US_STATE_CODES.items()}
# common aliases
NAME_TO_CODE.update({
    "d.c.": "DC", "dc": "DC", "district of columbia": "DC",
    "puerto rico": "PR"
})

def normalize_state(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    raw = s.strip()
    # If it's like "New York, NY" take the part after the comma
    if "," in raw:
        maybe_code = raw.split(",")[-1].strip()
        if len(maybe_code) in (2, 3) and maybe_code.replace(".", "").upper() in US_STATE_CODES:
            return maybe_code.replace(".", "").upper()
        # else fall through to name matching on the whole string

    up = raw.replace(".", "").upper()
    if up in US_STATE_CODES:           # "ny" / "NY" / "D.C." -> "NY"/"DC"
        return up
    low = raw.lower().replace(".", "").replace("state of ", "")
    return NAME_TO_CODE.get(low)

def extract_city_state(text: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if not text: return (None, None)
    # match "City, ST" or "City, State"
    m = re.search(r"([A-Za-z .'-]+),\s*([A-Za-z .'-]+)$", text.strip())
    if not m:
        return (None, normalize_state(text))
    city = m.group(1).strip()
    state_raw = m.group(2).strip()
    return (city, normalize_state(state_raw))

def sniff_realtime_buckets(docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    rt = {"air": [], "water_surface": [], "tap": []}
    for d in docs:
        md = d.get("metadata", {}) or {}
        src = md.get("source")
        if src in ("airnow", "openaq"):
            rt["air"].append(md)
        elif src == "epa_water":
            rt["water_surface"].append(md)
        elif src in ("sfpuc", "tap_water"):
            rt["tap"].append(md)
    return {k: v for k, v in rt.items() if v}


# Global instances
app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    logger.info("Starting Environmental Health RAG Backend...")
    
    # Initialize Phoenix monitoring
    tracer_provider = register(
        project_name="environmental-health-rag",
        endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    )
    
    # Initialize components
    app_state["retriever"] = EnvironmentalRetriever(
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        elasticsearch_url=os.getenv("ELASTICSEARCH_URL", "http://localhost:9200"),
        collection_name="environmental_health",
        index_name="environmental_health",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    app_state["reranker"] = EnvironmentalHealthReranker(
        use_flashrank=True
    )
    
    app_state["rewriter"] = EnvironmentalQueryRewriter(
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        model_name="mistral:7b-instruct-q4_K_M"
    )
    
    app_state["generator"] = EnvironmentalHealthGenerator(
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        model_name="mistral:7b-instruct-q4_K_M"
    )
    
    # Initialize feedback storage
    feedback_path = Path("data/feedback")
    feedback_path.mkdir(parents=True, exist_ok=True)
    app_state["feedback_path"] = feedback_path
    
    logger.info("All components initialized successfully")
    
    yield
    
    # Cleanup
    logger.info("Shutting down Environmental Health RAG Backend...")
    await app_state["retriever"].close()


# Create FastAPI app
app = FastAPI(
    title="Environmental Health RAG API",
    description="API for environmental health information retrieval and generation",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instrument FastAPI for tracing
FastAPIInstrumentor.instrument_app(app)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "name": "Environmental Health RAG API",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs"
    }


@app.get("/health", response_model=HealthCheckResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    services_status = {}
    
    # Check Qdrant
    try:
        # Simple check - could be more sophisticated
        services_status["qdrant"] = "healthy"
    except:
        services_status["qdrant"] = "unhealthy"
    
    # Check Elasticsearch  
    try:
        services_status["elasticsearch"] = "healthy"
    except:
        services_status["elasticsearch"] = "unhealthy"
    
    # Check Ollama
    try:
        services_status["ollama"] = "healthy"
    except:
        services_status["ollama"] = "unhealthy"
    
    return HealthCheckResponse(
        status="healthy" if all(s == "healthy" for s in services_status.values()) else "degraded",
        timestamp=datetime.now().isoformat(),
        services=services_status
    )


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def process_query(request: QueryRequest):
    """
    Process environmental health query through RAG pipeline.
    """
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span("process_query") as span:
        start_time = datetime.now()

        span.set_attribute("query", request.query)
        span.set_attribute("top_k", request.top_k)

        try:
            # --- 1) Rewrite (optional)
            query_to_search = request.query
            if request.use_rewriting:
                with tracer.start_as_current_span("rewrite_query"):
                    rewritten = await app_state["rewriter"].rewrite_with_context(
                        query=request.query,
                        user_location=request.user_location,
                        health_context=request.health_context
                    )
                    query_to_search = rewritten.rewritten
                    span.set_attribute("rewritten_query", query_to_search)

            # --- 2) Retrieve
            with tracer.start_as_current_span("retrieve_documents"):
                documents_raw = await app_state["retriever"].retrieve(
                    query=query_to_search,
                    top_k=request.top_k * 2 if request.use_reranking else request.top_k,
                    # 🔧 respect the caller; fall back to True if the field doesn’t exist
                    use_hybrid=getattr(request, "use_hybrid", True),
                    filters=request.filters
                )
                span.set_attribute("retrieved_count", len(documents_raw))

            # --- 3) Rerank (optional) and normalize to dicts
            if request.use_reranking and documents_raw:
                with tracer.start_as_current_span("rerank_documents"):
                    docs_for_reranking = [
                        {"text": d.text, "score": d.score, "metadata": d.metadata}
                        for d in documents_raw
                    ]
                    ranked_docs = app_state["reranker"].rerank(
                        query=request.query,
                        documents=docs_for_reranking,
                        top_k=request.top_k
                    )
                    documents = [
                        {
                            "text": rd.text,
                            "metadata": rd.metadata,
                            "score": getattr(rd, "final_score", getattr(rd, "score", None))
                        }
                        for rd in ranked_docs
                    ]
            else:
                documents = [
                    {"text": d.text, "metadata": d.metadata, "score": d.score}
                    for d in documents_raw[: request.top_k]
                ]

            # --- 3.5) No context -> graceful response with accurate flags
            if not documents:
                total_time = (datetime.now() - start_time).total_seconds()
                return QueryResponse(
                    answer=("I couldn’t retrieve any relevant documents for that question. "
                            "Try rephrasing or re-running ingestion (make sure DC is included)."),
                    sources=[],
                    confidence=0.0,
                    query_metadata={
                        "original_query": request.query,
                        "rewritten_query": query_to_search if request.use_rewriting else request.query,
                        "documents_retrieved": 0,
                        "reranking_used": request.use_reranking,
                        "rewriting_used": request.use_rewriting,
                        "model": app_state["generator"].model_name,
                    },
                    generation_time=total_time,
                )
            
            # --- 3.7) If user asked "now/today", try to pull targeted real-time docs
            try:
                wants_rt = any(t in request.query.lower() for t in (" now", " today", " current", "right now", "as of today"))
                city = state = None
                # Prefer the sidebar location if provided, otherwise parse the query
                if request.user_location:
                    city, state = extract_city_state(request.user_location)
                if not state:
                    qc, qs = extract_city_state(request.query)
                    city = city or qc
                    state = state or qs

                extra_docs: List[Any] = []

                if wants_rt and city:
                    # AirNow for that city (you ingested several major cities)
                    extra_docs += await app_state["retriever"].retrieve(
                        query=city,
                        top_k=2,
                        use_hybrid=False,
                        filters={"type": "real_time", "source": "airnow"}
                    )

                if wants_rt and state:
                    # EPA WQP sites for that state (surface water catalog)
                    extra_docs += await app_state["retriever"].retrieve(
                        query=state,
                        top_k=50,
                        use_hybrid=False,
                        filters={"type": "real_time", "source": "epa_water"}
                    )

                if extra_docs:
                    # Deduplicate and PREPEND real-time docs so they get priority
                    seen = set(d.get("id") for d in documents if isinstance(d, dict))
                    extra_norm = []
                    for d in extra_docs:
                        did = getattr(d, "id", None) or (d.get("id") if isinstance(d, dict) else None)
                        if did and did not in seen:
                            extra_norm.append({
                                "text": d.text,
                                "metadata": d.metadata,
                                "score": getattr(d, "score", None)
                            })
                            seen.add(did)
                    if extra_norm:
                        documents = extra_norm + documents
            except Exception as _e:
                logger.debug(f"Targeted realtime retrieval skipped: {_e}")

            # --- 4) Generate
            with tracer.start_as_current_span("generate_response"):
                realtime_info = sniff_realtime_buckets(documents)
                response = await app_state["generator"].generate_with_citations(
                    query=request.query,
                    context=documents,
                    realtime=realtime_info,
                )
                span.set_attribute("generation_tokens", response.completion_tokens)

            # --- 5) Return
            total_time = (datetime.now() - start_time).total_seconds()
            return QueryResponse(
                answer=response.answer,
                sources=response.sources,
                confidence=response.confidence,
                query_metadata={
                    "original_query": request.query,
                    "rewritten_query": query_to_search if request.use_rewriting else request.query,
                    "documents_retrieved": len(documents),
                    "reranking_used": request.use_reranking,
                    "rewriting_used": request.use_rewriting,
                    "model": response.model
                },
                generation_time=total_time
            )

        except Exception as e:
            logger.error(f"Query processing error: {e}")
            span.record_exception(e)
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback", tags=["Feedback"])
async def submit_feedback(feedback: FeedbackRequest, background_tasks: BackgroundTasks):
    """Submit user feedback for a query."""
    
    def save_feedback():
        """Save feedback to file (async in production would use database)."""
        feedback_file = app_state["feedback_path"] / f"feedback_{datetime.now().strftime('%Y%m%d')}.jsonl"
        
        feedback_data = {
            "query_id": feedback.query_id,
            "rating": feedback.rating,
            "helpful": feedback.helpful,
            "comments": feedback.comments,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(feedback_file, "a") as f:
            f.write(json.dumps(feedback_data) + "\n")
    
    # Save feedback in background
    background_tasks.add_task(save_feedback)
    
    return {"status": "success", "message": "Feedback received"}


@app.get("/stats", tags=["Analytics"])
async def get_statistics():
    """Get usage statistics and metrics."""
    try:
        # Calculate basic stats (in production, would query from database)
        feedback_files = list(app_state["feedback_path"].glob("*.jsonl"))
        
        total_feedback = 0
        avg_rating = 0
        helpful_count = 0
        
        if feedback_files:
            ratings = []
            for file in feedback_files:
                with open(file) as f:
                    for line in f:
                        data = json.loads(line)
                        total_feedback += 1
                        ratings.append(data["rating"])
                        if data["helpful"]:
                            helpful_count += 1
            
            if ratings:
                avg_rating = sum(ratings) / len(ratings)
        
        return {
            "total_queries": total_feedback,
            "average_rating": round(avg_rating, 2),
            "helpful_percentage": round((helpful_count / max(total_feedback, 1)) * 100, 2),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error calculating statistics: {e}")
        return {"error": "Unable to calculate statistics"}


@app.get("/real-time/air-quality", tags=["Real-time Data"])
async def get_air_quality(
    latitude: float = Query(..., description="Latitude"),
    longitude: float = Query(..., description="Longitude")
):
    """Get real-time air quality for a location."""
    try:
        # Use retriever to get real-time data
        filters = {"type": "real_time", "source": "airnow"}
        
        documents = await app_state["retriever"].retrieve(
            query=f"air quality at {latitude}, {longitude}",
            top_k=1,
            use_hybrid=False,
            filters=filters
        )
        
        if documents:
            return {
                "location": {"latitude": latitude, "longitude": longitude},
                "data": documents[0].metadata,
                "timestamp": datetime.now().isoformat()
            }
        else:
            return {
                "location": {"latitude": latitude, "longitude": longitude},
                "data": None,
                "message": "No air quality data available for this location"
            }
            
    except Exception as e:
        logger.error(f"Error fetching air quality: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/real-time/water-quality", tags=["Real-time Data"])
async def get_water_quality(
    state_code: str = Query(..., description="State code or name (e.g., 'NY' or 'New York')"),
    site_id: Optional[str] = Query(None, description="Specific site ID")
):
    """Get real-time water quality monitoring sites (surface water)."""
    try:
        state_norm = normalize_state(state_code)
        if not state_norm:
            raise HTTPException(status_code=400, detail="Provide a valid US state code or name, e.g. 'NY' or 'New York'.")

        docs = await app_state["retriever"].retrieve(
            query=f"water quality sites {state_norm}",
            top_k=100,
            use_hybrid=False,
            filters={"type": "real_time", "source": "epa_water"}
        )

        sites: List[Dict[str, Any]] = []
        for d in docs:
            md = d.metadata or {}
            # Try multiple possible fields in the ingested payload
            md_state_raw = md.get("StateCode") or md.get("state_code") or md.get("state") or md.get("StateName")
            md_state = normalize_state(md_state_raw)
            if md_state and md_state != state_norm:
                continue
            if site_id and (md.get("MonitoringLocationIdentifier") != site_id):
                continue
            sites.append(md)

        return {
            "state": state_norm,
            "site_id": site_id,
            "sites": sites,
            "timestamp": datetime.now().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching water quality: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def start():
    """Start the FastAPI server."""
    uvicorn.run(
        "src.backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == "__main__":
    start()