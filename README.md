# 🌍 Environmental Health RAG System

A production-ready Retrieval-Augmented Generation (RAG) system that provides authoritative answers about environmental health by combining real-time air/water quality data with EPA/CDC knowledge bases.

## 📋 Table of Contents
- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Solution Architecture](#solution-architecture)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Setup Instructions](#setup-instructions)
- [Usage Guide](#usage-guide)
- [Data Sources and Coverage](#data-sources-and-coverage)
- [System Limitations](#system-limitations)
- [Evaluation Results](#evaluation-results)
- [API Documentation](#api-documentation)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

## Overview

This project implements a comprehensive RAG (Retrieval-Augmented Generation) system focused on environmental health information. It demonstrates advanced techniques including hybrid search, document reranking, and query rewriting while providing practical value through integration with real environmental data sources.

Built as part of the DataTalks.Club LLM Zoomcamp 2025 curriculum, this system showcases production-ready architecture patterns while maintaining a scope suitable for educational purposes.

## Problem Statement

Environmental health information is fragmented across multiple government agencies and monitoring networks:
- Air quality data from AirNow and OpenAQ
- Water quality data from EPA's Water Quality Portal
- Health guidance from CDC reports
- Regulatory standards from EPA documents

Citizens need a unified interface to access this information with appropriate health context. This system bridges that gap by providing natural language access to authoritative environmental health data.

## Solution Architecture

```mermaid
graph TB
    subgraph "Data Sources"
        A[AirNow API]
        B[OpenAQ API]
        C[EPA Water Portal]
        D[EPA/CDC Documents]
    end
    
    subgraph "Ingestion Layer"
        E[Data Pipeline]
        F[Document Chunker]
    end
    
    subgraph "Storage Layer"
        G[Qdrant Vector DB]
        H[Elasticsearch BM25]
    end
    
    subgraph "RAG Pipeline"
        I[Query Rewriter]
        J[Hybrid Retriever]
        K[Reranker]
        L[Mistral-7B LLM]
    end
    
    subgraph "Interface Layer"
        M[Streamlit UI]
        N[FastAPI Backend]
    end
    
    subgraph "Observability"
        O[Phoenix Monitoring]
    end
    
    A --> E
    B --> E
    C --> E
    D --> F
    E --> G
    E --> H
    F --> G
    F --> H
    M --> N
    N --> I
    I --> J
    J --> K
    K --> L
    L --> N
    N --> O
```

## Features

### Core Capabilities
- **Hybrid Search**: Combines BM25 keyword search with semantic embeddings for optimal retrieval
- **Query Rewriting**: Multiple strategies (expansion, decomposition, step-back) to improve retrieval
- **Document Reranking**: Cross-encoder models to improve precision
- **Local LLM**: Privacy-preserving inference using Mistral-7B
- **Real-time Data Integration**: Current air and water quality data
- **Monitoring**: Complete observability with Phoenix
- **User Feedback**: Collection and tracking system
- **Real-time Context**: When a user asks ‘now/today’, the system prioritizes recently ingested ‘real_time’ docs (AirNow, OpenAQ, WQP) in generation.

### Technical Implementations
- ✅ Vector + BM25 hybrid retrieval with Reciprocal Rank Fusion
- ✅ Multiple query rewriting strategies
- ✅ Cross-encoder reranking with domain boosting
- ✅ OpenTelemetry tracing
- ✅ Async API architecture
- ✅ Docker containerization
- ✅ GPU acceleration support

## Technology Stack

- **Python 3.11**: Stable base with wide library support
- **UV**: Modern Python package management (10-100x faster than pip)
- **FastAPI**: High-performance async API framework
- **Streamlit**: Interactive web interface
- **Qdrant**: Vector database with hybrid search capabilities
- **Elasticsearch**: BM25 text search
- **Ollama**: Local LLM serving
- **Mistral-7B**: Open-source language model
- **Phoenix**: RAG-specific monitoring and observability
- **Docker Compose**: Multi-service orchestration

## Setup Instructions

### Prerequisites
- Docker and Docker Compose installed
- 16GB RAM minimum
- 50GB free disk space
- NVIDIA GPU with CUDA 12.1+ (optional but recommended)
- API keys (see below)

**Important runtime notes**
- Initial ingestion with defaults (9 AirNow cities, ~100 OpenAQ, ~4 states × ~80 WQP sites, 2 large PDFs) takes **~90 minutes** on a typical dev machine.
- You can reduce ingestion time by limiting scope, e.g.:
  - `WATER_STATES=MD`
  - `OPENAQ_LIMIT=20` (if you wire a variable; otherwise leave default)

**Do I need to rebuild after code changes?**
- If your docker compose uses **bind mounts** and `reload=True` (backend), you usually only need to **restart** services:
  - `docker compose restart backend frontend`
- If you **don’t** bind-mount source, or you changed dependencies, **rebuild**:
  - `docker compose build backend frontend && make up`
- You **do not** need to rebuild to refresh data. Just rerun:
  - `make ingest`

### Required API Keys

1. **AirNow API** (Free)
   - Register at: https://docs.airnowapi.org/
   - Rate limit: 500 requests/hour
   
2. **OpenAQ API** (Free)
   - Register at: https://api.openaq.org/register
   - Rate limit: 100 requests/minute
   
3. **OpenAI API** (Paid - for embeddings only)
   - Register at: https://platform.openai.com/
   - Cost: ~$0.01 per 1000 documents

### Installation Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/environmental-health-rag.git
cd environmental-health-rag
```

2. **Configure environment**
```bash
cp .env.example .env
# Edit .env and add your API keys
```

Required env vars (see `.env.example`):
- `QDRANT_URL` (default `http://localhost:6333`)
- `ELASTICSEARCH_URL` (default `http://localhost:9200`)
- `OPENAI_API_KEY` (embeddings only)
- `AIRNOW_API_KEY` (air quality)
- `OPENAQ_API_KEY` (air quality)
- `WATER_STATES` (comma-sep, default `MD,CA,NY,DC`)
- `AIRNOW_CITY_DELAY_SEC` (throttle; default `0.25`)
- `OTEL_EXPORTER_OTLP_ENDPOINT` (default `http://localhost:4317`)
- `OLLAMA_URL` (default `http://localhost:11434`)
- `BACKEND_URL` (default `http://localhost:8000`)
- `PHOENIX_URL` (default `http://localhost:6006`)

3. **Start services**
```bash
# Start all containers
make up

# Verify health
make health

# Pull Mistral model (4GB download)
make pull-model

# Run initial data ingestion (required!)
make ingest
```

4. **Access the application**
- Streamlit UI: http://localhost:8501
- API Documentation: http://localhost:8000/docs
- Phoenix Monitoring: http://localhost:6006
- Qdrant Dashboard: http://localhost:6333/dashboard

## Usage Guide

### Making Queries

The system can answer questions about:
- Air quality in specific cities (NYC, LA, Chicago, Houston, Phoenix)
- General environmental health topics
- EPA/CDC guidelines and standards
- Health effects of pollutants

**Example queries that work well:**
```
"What is the current air quality in New York?"
"What are the health effects of PM2.5 exposure?"
"What AQI level is safe for outdoor exercise?"
"How does air pollution affect children with asthma?"
```

### Refreshing Data

The system requires manual data refresh:
```bash
# Refresh all data
make ingest

# Quick test with minimal data
make ingest-quick
```

### API Usage

```python
import requests

response = requests.post(
    "http://localhost:8000/query",
    json={
        "query": "What is the air quality in Los Angeles?",
        "top_k": 5,
        "use_reranking": True,
        "use_rewriting": True
    }
)
print(response.json()["answer"])
```

## Data Sources and Coverage

### Air Quality Data
- **AirNow**: 9 major US cities (New York, Los Angeles, Chicago, Houston, Phoenix, Washington DC, San Francisco, Boston, Seattle)
- **OpenAQ**: ~100 global locations (configurable)
- **Freshness**: Data is materialized during `make ingest` and stored in Qdrant/Elasticsearch.

### Water Quality Data
- **Coverage**: Multi-state via `WATER_STATES` (default: MD, CA, NY, DC). ~80 monitoring sites per state are ingested (cap is configurable).
- **What’s stored per site**:
  - Station metadata (identifier, name, type, coordinates, org).
  - **Recent measurements (last ~14 days)** summarized into:
    - `latest`: compact snapshot with normalized keys (e.g., `ph`, `temperature`, `dissolved_oxygen`, `turbidity`, `e_coli`, `nitrate`) → `{value, unit, date}`
    - `stats`: basic min/max/median/count per characteristic
  - Example `metadata.latest` fields used by UI/answers: `ph`, `temperature`, `dissolved_oxygen`, `turbidity`, `e_coli`, `nitrate`.
- **Freshness**: Results are fetched and stored at ingest time; run `make ingest` to refresh.

### Document Corpus
- EPA Environmental Quality Index (EQI) Technical Report
- CDC Environmental Health report (curated PDF)
- Chunked into ~**5,500** searchable segments total (approx. 4,787 + 747 from latest run; may vary slightly run-to-run).

### Coverage Limitations
The system currently covers limited geographic areas to maintain manageable scope. To add more coverage:

```python
# Edit src/ingestion/pipeline.py to add your city:
cities = [
    ("YOUR_LAT", "YOUR_LON", "Your City"),
    # ... existing cities
]
```

## System Limitations

### Data Management
- **Manual refresh required**: No automatic data updates
- **Limited geographic coverage**: 5 US cities for air quality
- **Single state water data**: Maryland only
- **Static document corpus**: 2 EPA/CDC reports

### Technical Constraints
- **No authentication**: Open access for development
- **Data materialization**: External APIs are called during ingestion, not at query time. Freshness depends on when you last ran `make ingest`.
- **Simple feedback storage**: JSON files instead of database
- **Local deployment only**: No cloud infrastructure

### Operational Considerations
- **API rate limits**: 500/hour (AirNow), 100/min (OpenAQ)
- **Data freshness**: "Real-time" data becomes stale between refreshes
- **Resource usage**: GPU recommended for reasonable performance
- **User limitations**: Cannot trigger data updates from UI

## Evaluation Results

> **Note:** Replace [FILL] placeholders with your actual evaluation results

### Retrieval Performance

| Strategy | Precision@5 | Recall@5 | NDCG@5 | Latency |
|----------|------------|----------|---------|---------|
| Vector Only | [FILL] | [FILL] | [FILL] | [FILL]ms |
| BM25 Only | [FILL] | [FILL] | [FILL] | [FILL]ms |
| **Hybrid (RRF)** | **[FILL]** | **[FILL]** | **[FILL]** | [FILL]ms |
| Hybrid + Rerank | **[FILL]** | **[FILL]** | **[FILL]** | [FILL]ms |

### Generation Quality

| Model | Answer Quality | Hallucination Rate | Response Time |
|-------|---------------|-------------------|---------------|
| Mistral-7B-Q4 | [FILL]/10 | [FILL]% | [FILL]s |
| Mistral-7B-Q8 | [FILL]/10 | [FILL]% | [FILL]s |

### Query Rewriting Impact
- Before rewriting: [FILL]% retrieval relevance
- After rewriting: [FILL]% retrieval relevance
- Domain term expansion: +[FILL]% recall

### Running Evaluation
```bash
# Run complete evaluation suite
make evaluate

# Check results in Phoenix
open http://localhost:6006
```

## API Documentation

### Endpoints

#### POST /query
Process environmental health query through RAG pipeline.

**Request:**
```json
{
  "query": "string",
  "top_k": 5,
  "use_reranking": true,
  "use_rewriting": true,
  "filters": {},
  "user_location": "string",
  "health_context": "string"
}
```

**Response:**
```json
{
  "answer": "string",
  "sources": [...],
  "confidence": 0.85,
  "query_metadata": {...},
  "generation_time": 2.1
}
```

#### GET /health
Service health check endpoint.

#### POST /feedback
Submit user feedback for queries.

#### GET /stats
Usage statistics and metrics.

#### GET /real-time/air-quality
Params:
- `latitude` (float, required)
- `longitude` (float, required)

    Returns:
    
    ```json
    {
    "location": {"latitude": 38.8951, "longitude": -77.0364},
    "data": {
        "timestamp": "...",
        "measurements": [
        {"parameter":"PM2.5","aqi":57,"category":"Moderate","category_number":2, ...},
        ...
        ],
        "overall_aqi": 57,
        "overall_category": "Moderate"
    },
    "timestamp": "..."
    }
    ```

#### GET /real-time/water-quality
Params:
- `state_code` (string, required; accepts "NY" or "New York"; normalized internally)
- `site_id` (string, optional; filter to a specific site)

    Returns:
    ```json
    {
    "state": "NY",
    "site_id": null,
    "sites": [
        {
        "source": "epa_water",
        "type": "real_time",
        "timestamp": "...",
        "state": "NY",
        "site_id": "USGS-01649025",
        "site_name": "WASHINGTON CHANNEL AT WASHINGTON, DC",
        "latest": {
            "ph": {"value": 7.4, "unit": "SU", "date": "2025-10-06"},
            "temperature": {"value": 18.3, "unit": "deg C", "date": "..."},
            "dissolved_oxygen": {"value": 7.1, "unit": "mg/L", "date": "..."},
            "turbidity": {"value": 3.2, "unit": "NTU", "date": "..."},
            "e_coli": {"value": 120, "unit": "CFU/100mL", "date": "..."},
            "nitrate": {"value": 0.9, "unit": "mg/L", "date": "..."}
        },
        "stats": { "...": { "min": ..., "median": ..., "max": ..., "count": ... } },
        "samples_total": 123,
        "...": "raw site metadata"
        }
    ],
    "timestamp": "..."
    }
    ```

## Troubleshooting

### Common Issues and Solutions

**Services won't start**
```bash
# Clean and rebuild
docker-compose down -v
docker system prune -f
docker-compose build --no-cache
make up
```

**UV not found error**
```bash
# UV installs to /root/.local/bin
# Already configured in Dockerfiles
docker-compose build --no-cache backend
```

**Out of memory**
```bash
# Use smaller model
docker exec ollama ollama pull mistral:7b-instruct-q4_K_S

# Check memory usage
docker stats
```

**Slow responses**
- Reduce `top_k` parameter in queries
- Disable reranking for speed
- Ensure GPU is being utilized: `nvidia-smi`

**No data returned**
```bash
# Data ingestion probably failed or wasn't run
make ingest
make data-status  # Verify data exists
```

**Water results show only site names (no numbers)**
- Ensure you ran ingestion after updating `scrapers.py` / `pipeline.py`.
- In logs you should see lines like: `WQP: MD -> 80 docs (with measurements where available)`.
- If not, verify `WATER_STATES` and network access to `waterqualitydata.us`.

**Air quality returns empty**
- Confirm `AIRNOW_API_KEY` is set and valid.
- Check logs for `AirNow cities` progress and indexing counts > 0.

## Project Structure

```
environmental-health-rag/
├── docker-compose.yml       # Service orchestration
├── Dockerfile.*            # Container definitions
├── pyproject.toml          # Python dependencies (UV)
├── Makefile               # Development commands
├── .env.example           # Environment template
├── README.md              # This file
│
├── src/
│   ├── ingestion/        # Data pipeline
│   │   ├── pipeline.py   # Main orchestrator
│   │   ├── scrapers.py   # API clients
│   │   ├── chunkers.py   # Document processing
│   │   └── indexers.py   # Storage layer
│   │
│   ├── agent/           # RAG implementation
│   │   ├── retriever.py # Hybrid search
│   │   ├── reranker.py  # Document reranking
│   │   ├── rewriter.py  # Query enhancement
│   │   └── generator.py # LLM integration
│   │
│   ├── backend/         # API layer
│   │   └── main.py      # FastAPI application
│   │
│   ├── frontend/        # User interface
│   │   └── app.py       # Streamlit dashboard
│   │
│   └── evaluation/      # Testing
│       └── evaluate.py  # Evaluation suite
│
├── data/               # Data storage
├── logs/               # Application logs
├── notebooks/          # Development notebooks
└── evaluation/         # Test results
```

## Future Improvements

### Short-term Enhancements
- Add more cities to air quality coverage
- Include additional states for water quality
- Implement result caching for common queries
- Add more EPA/CDC documents to corpus
- Auto-scheduled ingestion (cron)
- Add local, up-to-date, tap water quality data

### Long-term Development
- Continuous data ingestion with scheduling
- Authentication and user management
- Cloud deployment with auto-scaling
- Advanced monitoring and alerting
- Fine-tuned models for environmental domain
- GraphQL API for flexible querying

## Contributing

Suggestions and feedback are welcome through GitHub issues.

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- DataTalks.Club for the LLM Zoomcamp course structure
- EPA and CDC for public environmental health data
- Open-source community for the excellent tools and frameworks

---

**Author**: Yan A. Nusinovich  
**Course**: DataTalks.Club LLM Zoomcamp 2025