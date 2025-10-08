"""
Document chunking module for processing PDFs and text documents.
Implements smart chunking with overlap and metadata preservation.
"""

import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import json

import pypdf
from langchain.text_splitter import RecursiveCharacterTextSplitter
from bs4 import BeautifulSoup
import tiktoken
from loguru import logger

_TOCLIKE_PAT = re.compile(r"^\s*(contents|table of contents|index)$", re.I)
_PAGENUM_PAT = re.compile(r"^\s*\d+\s*$")


@dataclass
class ChunkMetadata:
    """Metadata for a document chunk."""
    chunk_id: str
    text: str
    page: Optional[int]
    chunk_index: int
    total_chunks: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class DocumentChunker:
    """Smart document chunker with overlap and metadata preservation."""
    
    def __init__(
        self, 
        chunk_size: int = 1000, 
        chunk_overlap: int = 200,
        encoding_model: str = "cl100k_base",
        max_pages: int = 120,          # guardrail
        min_chunk_chars: int = 200,    # skip tiny
        max_chunks: int = 2000,        # hard cap
        drop_toc_like: bool = True,    # skip TOC/index pages
        dedup_window: int = 50,        # remember last N chunk hashes
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_pages = max_pages
        self.min_chunk_chars = min_chunk_chars
        self.max_chunks = max_chunks
        self.drop_toc_like = drop_toc_like
        self.dedup_window = dedup_window
        self.encoding = tiktoken.get_encoding(encoding_model)
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._token_length,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        # Environmental health specific patterns
        self.section_patterns = {
            "health_effects": r"(?i)(health\s+effects?|health\s+impacts?|exposure\s+effects?)",
            "regulations": r"(?i)(regulations?|standards?|guidelines?|limits?)",
            "methodology": r"(?i)(methods?|methodology|procedures?|protocols?)",
            "results": r"(?i)(results?|findings?|observations?|data)",
            "recommendations": r"(?i)(recommendations?|suggested?|advised?|guidelines?)"
        }

    def _looks_like_toc(self, text: str) -> bool:
        head = "\n".join(text.splitlines()[:5])
        return bool(_TOCLIKE_PAT.search(head))

    def _normalize(self, s: str) -> str:
        s = re.sub(r"\s+", " ", s.strip())
        return s

    def _hash(self, s: str) -> str:
        return hashlib.md5(s.encode("utf-8")).hexdigest()

    def _token_length(self, text: str) -> int:
        """Calculate token length of text."""
        return len(self.encoding.encode(text))
    
    async def chunk_pdf(self, pdf_path: Path) -> List[ChunkMetadata]:
        """Chunk a PDF document."""
        chunks: list[ChunkMetadata] = []
        recent_hashes: list[str] = []
        
        try:
            # Read PDF
            with open(pdf_path, 'rb') as f:
                reader = pypdf.PdfReader(f)
                
                # Extract metadata
                doc_metadata = self._extract_pdf_metadata(reader, pdf_path)
                
                # Process each page
                full_text = ""
                page_texts = []
                
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text()
                    page_text = self._clean_text(page_text)
                    page_texts.append((page_num + 1, page_text))
                    full_text += page_text + "\n\n"
                
                # Smart chunking based on sections
                sections = self._identify_sections(full_text)
                
                # Create chunks
                chunk_index = 0
                for section_type, section_text, start_char in sections:
                    # Split section into chunks
                    section_chunks = self.text_splitter.split_text(section_text)
                    
                    for chunk_text in section_chunks:
                        # Find which page this chunk belongs to
                        page_num = self._find_page_for_position(start_char, page_texts)
                        
                        # Create chunk metadata
                        chunk_id = self._generate_chunk_id(pdf_path.stem, chunk_index)
                        
                        chunk = ChunkMetadata(
                            chunk_id=chunk_id,
                            text=chunk_text,
                            page=page_num,
                            chunk_index=chunk_index,
                            total_chunks=0,  # Will update later
                            start_char=start_char,
                            end_char=start_char + len(chunk_text),
                            metadata={
                                **doc_metadata,
                                "section_type": section_type,
                                "token_count": self._token_length(chunk_text)
                            }
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                        start_char += len(chunk_text)
                
                # Update total chunks
                for chunk in chunks:
                    chunk.total_chunks = len(chunks)
                
                logger.info(f"Created {len(chunks)} chunks from {pdf_path.name}")
                
        except Exception as e:
            logger.error(f"Error chunking PDF {pdf_path}: {e}")
        
        return chunks
    
    async def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[ChunkMetadata]:
        """Chunk plain text."""
        chunks = []
        metadata = metadata or {}
        
        # Clean text
        text = self._clean_text(text)
        
        # Identify sections
        sections = self._identify_sections(text)
        
        # Create chunks
        chunk_index = 0
        for section_type, section_text, start_char in sections:
            section_chunks = self.text_splitter.split_text(section_text)
            
            for chunk_text in section_chunks:
                chunk_id = self._generate_chunk_id(metadata.get("source", "text"), chunk_index)
                
                chunk = ChunkMetadata(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    page=None,
                    chunk_index=chunk_index,
                    total_chunks=0,  # Will update later
                    start_char=start_char,
                    end_char=start_char + len(chunk_text),
                    metadata={
                        **metadata,
                        "section_type": section_type,
                        "token_count": self._token_length(chunk_text)
                    }
                )
                chunks.append(chunk)
                chunk_index += 1
                start_char += len(chunk_text)
        
        # Update total chunks
        for chunk in chunks:
            chunk.total_chunks = len(chunks)
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Fix common PDF extraction issues
        text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)  # Add space between camelCase
        text = re.sub(r'\s*\n\s*', '\n', text)  # Clean up newlines
        text = re.sub(r'[^\S\n]+', ' ', text)  # Normalize spaces
        
        # Remove page numbers and headers/footers (common patterns)
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^Page \d+.*$', '', text, flags=re.MULTILINE)
        
        return text.strip()
    
    def _identify_sections(self, text: str) -> List[tuple[str, str, int]]:
        """Identify document sections based on patterns."""
        sections = []
        
        # Find all section headers
        section_positions = []
        for section_type, pattern in self.section_patterns.items():
            for match in re.finditer(pattern, text):
                section_positions.append((match.start(), section_type))
        
        # Sort by position
        section_positions.sort(key=lambda x: x[0])
        
        # Extract sections
        if not section_positions:
            # No sections found, treat as single section
            sections.append(("general", text, 0))
        else:
            # Add content before first section
            if section_positions[0][0] > 0:
                sections.append(("introduction", text[:section_positions[0][0]], 0))
            
            # Add identified sections
            for i, (pos, section_type) in enumerate(section_positions):
                # Find end of section
                if i < len(section_positions) - 1:
                    end_pos = section_positions[i + 1][0]
                else:
                    end_pos = len(text)
                
                section_text = text[pos:end_pos]
                if section_text.strip():
                    sections.append((section_type, section_text, pos))
        
        return sections
    
    def _find_page_for_position(self, position: int, page_texts: List[tuple[int, str]]) -> int:
        """Find which page a character position belongs to."""
        cumulative_length = 0
        
        for page_num, page_text in page_texts:
            page_length = len(page_text)
            if cumulative_length <= position < cumulative_length + page_length:
                return page_num
            cumulative_length += page_length + 2  # +2 for "\n\n" between pages
        
        # Default to last page if not found
        return page_texts[-1][0] if page_texts else 1
    
    def _extract_pdf_metadata(self, reader: pypdf.PdfReader, pdf_path: Path) -> Dict[str, Any]:
        """Extract metadata from PDF."""
        metadata = {
            "filename": pdf_path.name,
            "filepath": str(pdf_path),
            "num_pages": len(reader.pages)
        }
        
        # Try to extract PDF metadata
        if reader.metadata:
            pdf_meta = reader.metadata
            metadata.update({
                "title": pdf_meta.get('/Title', pdf_path.stem),
                "author": pdf_meta.get('/Author', ''),
                "subject": pdf_meta.get('/Subject', ''),
                "creator": pdf_meta.get('/Creator', ''),
                "producer": pdf_meta.get('/Producer', ''),
                "creation_date": str(pdf_meta.get('/CreationDate', ''))
            })
        
        # Detect document type from filename or content
        filename_lower = pdf_path.name.lower()
        if 'epa' in filename_lower:
            metadata["source_agency"] = "EPA"
        elif 'cdc' in filename_lower:
            metadata["source_agency"] = "CDC"
        elif 'who' in filename_lower:
            metadata["source_agency"] = "WHO"
        else:
            metadata["source_agency"] = "Unknown"
        
        return metadata
    
    def _generate_chunk_id(self, source: str, index: int) -> str:
        """Generate unique chunk ID."""
        content = f"{source}_{index}"
        return hashlib.md5(content.encode()).hexdigest()[:12]
    
    async def chunk_html(self, html_content: str, metadata: Dict[str, Any] = None) -> List[ChunkMetadata]:
        """Chunk HTML content."""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Extract text
        text = soup.get_text()
        
        # Clean and chunk
        return await self.chunk_text(text, metadata)


class SmartChunker(DocumentChunker):
    """Advanced chunker with environmental health domain knowledge."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Environmental health specific terms to preserve
        self.important_terms = {
            "pollutants": ["PM2.5", "PM10", "NO2", "SO2", "O3", "CO", "VOCs"],
            "health_conditions": ["asthma", "cardiovascular", "respiratory", "cancer", "neurological"],
            "regulations": ["NAAQS", "MCL", "MCLG", "EPA", "CDC", "WHO"],
            "metrics": ["AQI", "μg/m³", "ppb", "ppm", "mg/L"]
        }
    
    def _should_preserve_boundary(self, text: str, position: int) -> bool:
        """Check if a boundary should be preserved for important terms."""
        # Look ahead and behind for important terms
        context_window = 50
        start = max(0, position - context_window)
        end = min(len(text), position + context_window)
        context = text[start:end].lower()
        
        # Check for important terms
        for category, terms in self.important_terms.items():
            for term in terms:
                if term.lower() in context:
                    return True
        
        return False
    
    async def chunk_with_context(self, text: str, metadata: Dict[str, Any] = None) -> List[ChunkMetadata]:
        """Chunk with additional context preservation."""
        chunks = await self.chunk_text(text, metadata)
        
        # Add context to chunks
        for i, chunk in enumerate(chunks):
            # Add previous chunk summary if available
            if i > 0:
                prev_summary = self._summarize_chunk(chunks[i-1].text)
                chunk.metadata["previous_context"] = prev_summary
            
            # Add next chunk summary if available
            if i < len(chunks) - 1:
                next_summary = self._summarize_chunk(chunks[i+1].text)
                chunk.metadata["next_context"] = next_summary
        
        return chunks
    
    def _summarize_chunk(self, text: str, max_length: int = 100) -> str:
        """Create a brief summary of a chunk."""
        # Simple extractive summary - take first sentence
        sentences = text.split('. ')
        if sentences:
            summary = sentences[0]
            if len(summary) > max_length:
                summary = summary[:max_length] + "..."
            return summary
        return text[:max_length] if len(text) > max_length else text