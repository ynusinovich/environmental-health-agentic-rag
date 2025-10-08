"""
Main data ingestion pipeline for Environmental Health RAG System.
Orchestrates data collection from multiple sources and indexing.
"""

import os
import sys
import json
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass

import click
from tqdm import tqdm
from loguru import logger
from dotenv import load_dotenv

from src.ingestion.scrapers import (
    AirNowScraper,
    OpenAQScraper,
    EPAWaterScraper,
    DocumentDownloader
)
from src.ingestion.chunkers import DocumentChunker, ChunkMetadata
from src.ingestion.indexers import VectorIndexer, TextIndexer

# Load environment variables
load_dotenv()

# Configure logging
logger.remove()
logger.add(sys.stderr, level="INFO")
logger.add("logs/ingestion.log", rotation="10 MB", retention="7 days")

AIRNOW_CITY_DELAY_SEC = float(os.getenv("AIRNOW_CITY_DELAY_SEC", "0.25"))

@dataclass
class IngestionConfig:
    """Configuration for the ingestion pipeline."""
    
    # API configurations
    airnow_api_key: str = os.getenv("AIRNOW_API_KEY", "")
    openaq_api_key: str = os.getenv("OPENAQ_API_KEY", "")
    
    # Database URLs
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    elasticsearch_url: str = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    
    # OpenAI for embeddings
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    
    # Data paths
    raw_data_path: Path = Path("data/raw")
    processed_data_path: Path = Path("data/processed")
    
    # Collection names
    vector_collection: str = "environmental_health"
    text_index: str = "environmental_health"
    
    # Chunking parameters
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Ingestion settings
    batch_size: int = 100
    sample_mode: bool = False
    force_reindex: bool = False


class IngestionPipeline:
    """Main ingestion pipeline orchestrator."""
    
    def __init__(self, config: IngestionConfig):
        self.config = config
        
        # Initialize scrapers
        self.airnow_scraper = AirNowScraper(config.airnow_api_key)
        self.openaq_scraper = OpenAQScraper(config.openaq_api_key)
        self.water_scraper = EPAWaterScraper()
        self.doc_downloader = DocumentDownloader(config.raw_data_path)
        
        # Initialize processors
        self.chunker = DocumentChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        
        # Initialize indexers
        self.vector_indexer = VectorIndexer(
            qdrant_url=config.qdrant_url,
            collection_name=config.vector_collection,
            openai_api_key=config.openai_api_key
        )
        self.text_indexer = TextIndexer(
            elasticsearch_url=config.elasticsearch_url,
            index_name=config.text_index
        )
        
        # Create directories
        config.raw_data_path.mkdir(parents=True, exist_ok=True)
        config.processed_data_path.mkdir(parents=True, exist_ok=True)
    
    async def ingest_realtime_data(self) -> Dict[str, int]:
        """Ingest real-time environmental data from APIs."""
        # Fetch EPA Water Quality data (sites  recent results)
        logger.info("Fetching EPA Water Quality data (sites  recent results)...")
        counts = {}
        
        # Fetch AirNow data for major US cities
        if self.config.airnow_api_key:
            logger.info("Fetching AirNow data...")
            cities = [
                ("40.7128", "-74.0060", "New York"),
                ("34.0522", "-118.2437", "Los Angeles"),
                ("41.8781", "-87.6298", "Chicago"),
                ("29.7604", "-95.3698", "Houston"),
                ("33.4484", "-112.0740", "Phoenix"),
                ("38.9072", "-77.0369", "Washington DC"),
                ("37.7749", "-122.4194", "San Francisco"),
                ("42.3601", "-71.0589", "Boston"),
                ("47.6062", "-122.3321", "Seattle"),
            ]

            if self.config.sample_mode:
                cities = cities[:4] 
            
            airnow_docs = []
            for lat, lon, city in tqdm(cities, desc="AirNow cities"):
                try:
                    data = await self.airnow_scraper.get_current_conditions(lat, lon)
                    if data:
                        doc = self._format_airnow_doc(data, city, lat, lon)
                        airnow_docs.append(doc)
                except Exception as e:
                    err_name = type(e).__name__
                    details = str(e) or repr(e)
                    logger.error(f"Error fetching AirNow data for {city}: {err_name}: {details}")
                await asyncio.sleep(AIRNOW_CITY_DELAY_SEC)
            
            counts["airnow"] = len(airnow_docs)
            await self._index_documents(airnow_docs, source="airnow")
        
        # Fetch OpenAQ global data
        if self.config.openaq_api_key:
            logger.info("Fetching OpenAQ data...")
            try:
                locations = await self.openaq_scraper.get_locations(limit=100 if not self.config.sample_mode else 10)
                openaq_docs = [self._format_openaq_doc(loc) for loc in locations]
                counts["openaq"] = len(openaq_docs)
                await self._index_documents(openaq_docs, source="openaq")
            except Exception as e:
                logger.error(f"Error fetching OpenAQ data: {e}")
                counts["openaq"] = 0
        
        # Fetch EPA Water Quality data (multiple default states)
        logger.info("Fetching EPA Water Quality data...")

        states_env = os.getenv("WATER_STATES", "MD,CA,NY,DC")
        water_states = [s.strip() for s in states_env.split(",") if s.strip()]
        if self.config.sample_mode:
            water_states = ["MD"]

        total_water = 0
        all_water_docs: List[Dict[str, Any]] = []

        sem = asyncio.Semaphore(8)  # be nice to WQP

        async def site_to_doc(site: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            site_id = site.get("MonitoringLocationIdentifier") or site.get("monitoringLocationIdentifier")
            if not site_id:
                return None
            try:
                async with sem:
                    summary = await self.water_scraper.get_recent_results_for_site(site_id, days=14, max_records=300)
                return self._format_water_doc(site, summary)
            except Exception as e:
                logger.debug(f"WQP results failed for {site_id}: {e}")
                return self._format_water_doc(site, None)

        for st in water_states:
            try:
                sites = await self.water_scraper.get_sites_by_state(
                    state_code=st,
                    limit=80 if not self.config.sample_mode else 10
                )
                # (Optional) cap to reduce requests in non-sample mode
                sites = sites[:80] if not self.config.sample_mode else sites[:10]

                tasks = [asyncio.create_task(site_to_doc(s)) for s in sites]
                docs = [d for d in await asyncio.gather(*tasks) if d]
                logger.info(f"WQP: {st} -> {len(docs)} docs (with measurements where available)")
                total_water += len(docs)
                all_water_docs.extend(docs)
            except Exception as e:
                logger.error(f"Error fetching water quality data for {st}: {e}")

        counts["water"] = total_water
        if all_water_docs:
            await self._index_documents(all_water_docs, source="epa_water")
                
        return counts
    
    async def ingest_documents(self) -> Dict[str, int]:
        """Ingest and chunk PDF/text documents."""
        logger.info("Starting document ingestion...")
        
        # Download documents (EPA  CDC curated lists)
        downloaded_paths = await self.doc_downloader.download_all_documents()
        if not downloaded_paths:
            logger.warning("No documents downloaded.")
        
        # Process and chunk documents
        counts = {}
        for pdf_file in downloaded_paths:
            logger.info(f"Processing {pdf_file.name}...")
            try:
                chunks = await self.chunker.chunk_pdf(pdf_file)
                
                # Save processed chunks
                processed_file = self.config.processed_data_path / f"{pdf_file.stem}_chunks.json"
                with open(processed_file, "w") as f:
                    json.dump([chunk.to_dict() for chunk in chunks], f, indent=2)
                
                # Index chunks
                docs = [self._chunk_to_doc(chunk, pdf_file.stem) for chunk in chunks]
                
                if self.config.sample_mode:
                    docs = docs[:20]  # Only first 20 chunks in sample mode
                
                counts[pdf_file.stem] = len(docs)
                await self._index_documents(docs, source=pdf_file.stem)
                
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {e}")
                counts[pdf_file.stem] = 0
        
        return counts
    
    async def _index_documents(self, documents: List[Dict[str, Any]], source: str):
        """Index documents to both vector and text stores."""
        if not documents:
            return
        
        logger.info(f"Indexing {len(documents)} documents from {source}...")
        
        # Index in batches
        for i in range(0, len(documents), self.config.batch_size):
            batch = documents[i:i + self.config.batch_size]
            
            # Index to vector store
            try:
                await self.vector_indexer.index_batch(batch)
            except Exception as e:
                logger.error(f"Error indexing to vector store: {e}")
            
            # Index to text store
            try:
                await self.text_indexer.index_batch(batch)
            except Exception as e:
                logger.error(f"Error indexing to text store: {e}")
    
    def _format_airnow_doc(self, data: Dict, city: str, lat: str, lon: str) -> Dict[str, Any]:
        """Format AirNow data into document."""
        return {
            "id": f"airnow_{city}_{datetime.now().isoformat()}",
            "text": f"Air Quality in {city} ({lat},{lon}): {json.dumps(data, indent=2)}",
             
            "metadata": {
                "source": "airnow",
                "city": city,
                "latitude": float(lat),
                "longitude": float(lon),
                "timestamp": datetime.now().isoformat(),
                "type": "real_time",
                **data
            }
        }
    
    def _format_openaq_doc(self, data: Dict) -> Dict[str, Any]:
        """Format OpenAQ data into document."""
        return {
            "id": f"openaq_{data.get('id', '')}_{datetime.now().isoformat()}",
            "text": f"Air Quality Measurement: {json.dumps(data, indent=2)}",
            "metadata": {
                "source": "openaq",
                "timestamp": datetime.now().isoformat(),
                "type": "real_time",
                **data
            }
        }
    
    def _format_water_doc(self, site: Dict[str, Any], summary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Format EPA water site + recent measurements into a single document."""
        site_id = site.get("MonitoringLocationIdentifier") or site.get("monitoringLocationIdentifier", "")
        name = site.get("MonitoringLocationName") or site.get("monitoringLocationName") or "Monitoring Site"
        state = (
            site.get("StateCode")
            or site.get("stateCode")
            or site.get("StateName")
            or (site.get("Raw") or {}).get("StateCode")
            or (site.get("Raw") or {}).get("StateName")
            or ""
        )
        latest = (summary or {}).get("latest") or {}

        # Render a compact human text for embeddings/search
        parts = [f"Water Quality at {name} ({site_id})"]
        nice = []
        for k in ("ph", "temperature", "dissolved_oxygen", "turbidity", "e_coli", "nitrate"):
            v = latest.get(k)
            if v and v.get("value") is not None:
                unit = v.get("unit") or ""
                nice.append(f"{k.replace('_',' ').title()}={v['value']} {unit}".strip())
        if nice:
            parts.append("Latest: " + "; ".join(nice))
        if latest:
            # pick most recent date across keys
            dates = [v.get("date") for v in latest.values() if v.get("date")]
            if dates:
                parts.append(f"Observed through {max(dates)}")
        parts.append("Source: EPA Water Quality Portal")
        text = ". ".join(parts)

        meta = {
            "source": "epa_water",
            "type": "real_time",
            "timestamp": datetime.now().isoformat(),
            "state": state,
            "site_id": site_id,
            "site_name": name,
            "latest": latest,  # what UI/answers will use
            "recent_stats": (summary or {}).get("stats"),
            "characteristics": (summary or {}).get("characteristics", []),
            "samples_total": (summary or {}).get("samples_total", 0),
            **site,
        }
        return {
            "id": f"water_{site_id}_{datetime.now().isoformat()}",
            "text": text,
            "metadata": meta,
        }
    
    def _chunk_to_doc(self, chunk: ChunkMetadata, source: str) -> Dict[str, Any]:
        """Convert chunk to document format."""
        return {
            "id": f"{source}_chunk_{chunk.chunk_id}",
            "text": chunk.text,
            "metadata": {
                "source": source,
                "type": "document",
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "timestamp": datetime.now().isoformat(),
                **chunk.metadata
            }
        }
    
    async def run(self):
        """Run the complete ingestion pipeline."""
        try:
            logger.info("=" * 50)
            logger.info("Starting Environmental Health RAG Ingestion Pipeline")
            logger.info(f"Sample mode: {self.config.sample_mode}")
            logger.info("=" * 50)
            
            # Initialize stores if needed
            if self.config.force_reindex:
                logger.warning("Force reindex enabled - clearing existing data...")
                await self.vector_indexer.clear_collection()
                await self.text_indexer.clear_index()
            
            await self.vector_indexer.initialize()
            await self.text_indexer.initialize()
            
            # Run ingestion tasks
            results = {}
            
            # Ingest real-time data
            realtime_counts = await self.ingest_realtime_data()
            results["realtime"] = realtime_counts
            
            # Ingest documents
            doc_counts = await self.ingest_documents()
            results["documents"] = doc_counts
            
            # Print summary
            logger.info("=" * 50)
            logger.info("Ingestion Complete!")
            logger.info("Summary:")
            
            total_docs = 0
            for category, counts in results.items():
                logger.info(f"\n{category.upper()}:")
                for source, count in counts.items():
                    logger.info(f"  {source}: {count} documents")
                    total_docs += count
            
            logger.info(f"\nTotal documents indexed: {total_docs}")
            logger.info("=" * 50)
            
            # Save results
            results_file = self.config.processed_data_path / f"ingestion_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)

        finally:
            # Always close the downloader's session
            try:
                await self.doc_downloader.close()
            except Exception as e:
                logger.debug(f"Error closing doc downloader session: {e}")

            # NEW: close the index clients to avoid "Unclosed client session" warnings
            try:
                await self.text_indexer.close()
            except Exception as e:
                logger.debug(f"Error closing text indexer: {e}")

            try:
                self.vector_indexer.close()
            except Exception as e:
                logger.debug(f"Error closing vector indexer: {e}")
        
        return results


@click.command()
@click.option("--sample", is_flag=True, help="Run in sample mode with limited data")
@click.option("--force", is_flag=True, help="Force reindex by clearing existing data")
def main(sample: bool, force: bool):
    """Main entry point for the ingestion pipeline."""
    config = IngestionConfig(
        sample_mode=sample,
        force_reindex=force
    )
    
    pipeline = IngestionPipeline(config)
    
    # Run async pipeline
    asyncio.run(pipeline.run())


if __name__ == "__main__":
    main()