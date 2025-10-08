"""
Response generation module using local LLM (Ollama).
Handles prompt construction and response generation for environmental health queries.
"""

import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import asyncio
from datetime import datetime, timezone
from string import Template

import ollama
from loguru import logger


REALTIME_TRIGGERS = {"today", "now", "right now", "current", "as of today"}


def _wants_realtime(q: str) -> bool:
    ql = (q or "").lower()
    return any(t in ql for t in REALTIME_TRIGGERS)


def _has_live_realtime(rt: dict | None) -> bool:
    """
    Return True iff we actually have live payloads.
    Accept whatever shape your real-time collectors use:
      - {"air": {...}} or {"water": {...}} etc.
    """
    if not rt or not isinstance(rt, dict):
        return False
    # Any non-empty payload counts as "live"
    for v in rt.values():
        if isinstance(v, dict) and len(v) > 0:
            return True
        if isinstance(v, list) and len(v) > 0:
            return True
    return False


@dataclass
class GeneratedResponse:
    """Container for generated response with metadata."""
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    prompt_tokens: int
    completion_tokens: int
    generation_time: float
    model: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "answer": self.answer,
            "sources": self.sources,
            "confidence": self.confidence,
            "tokens": {
                "prompt": self.prompt_tokens,
                "completion": self.completion_tokens,
                "total": self.prompt_tokens + self.completion_tokens
            },
            "generation_time": self.generation_time,
            "model": self.model
        }


class ResponseGenerator:
    """Generate responses using local LLM with RAG context."""
    
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model_name: str = "mistral:7b-instruct-q4_K_M",
        temperature: float = 0.3,
        max_tokens: int = 1000
    ):
        self.ollama_url = ollama_url
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # System prompt for environmental health expertise
        self.system_prompt = """You are an expert environmental health assistant with deep knowledge of EPA and CDC guidelines. 
Your role is to provide accurate, helpful information about environmental health topics including air quality, water quality, and exposure risks.

Key principles:
1. Always cite specific sources when available
2. Prioritize human health and safety
3. Provide actionable recommendations
4. Acknowledge uncertainty when appropriate
5. Use clear, accessible language

When answering questions:
- Reference specific EPA/CDC standards and guidelines
- Explain health implications clearly
- Suggest practical actions people can take
- Include relevant measurements and thresholds"""
    
    async def generate(
        self,
        query: str,
        context: List[Dict[str, Any]],
        prompt_template: Optional[str] = None,
        include_sources: bool = True
    ) -> GeneratedResponse:
        """
        Generate response based on query and retrieved context.
        
        Args:
            query: User query
            context: Retrieved documents with text and metadata
            prompt_template: Optional custom prompt template
            include_sources: Whether to include source citations
        
        Returns:
            GeneratedResponse object
        """
        start_time = datetime.now()
        
        # Build prompt
        prompt = self._build_prompt(query, context, prompt_template)
        
        try:
            # Generate response
            response = await asyncio.to_thread(
                ollama.generate,
                model=self.model_name,
                prompt=prompt,
                system=self.system_prompt,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "stop": ["</answer>", "Human:", "User:"]
                }
            )
            
            # Parse response
            answer = self._parse_response(response['response'])
            
            # Extract sources if requested
            sources = self._extract_sources(context) if include_sources else []
            
            # Calculate confidence (simplified)
            confidence = self._calculate_confidence(answer, context)
            
            # Get token counts (if available in response)
            prompt_tokens = response.get('prompt_eval_count', 0)
            completion_tokens = response.get('eval_count', 0)
            
            # Calculate generation time
            generation_time = (datetime.now() - start_time).total_seconds()
            
            return GeneratedResponse(
                answer=answer,
                sources=sources,
                confidence=confidence,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                generation_time=generation_time,
                model=self.model_name
            )
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            # Return fallback response
            return GeneratedResponse(
                answer="I apologize, but I'm unable to generate a response at this time. Please try again.",
                sources=[],
                confidence=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                generation_time=0.0,
                model=self.model_name
            )
    
    def _build_prompt(
        self,
        query: str,
        context: List[Dict[str, Any]],
        template: Optional[str] = None
    ) -> str:
        """Build prompt with query and context."""
        context_text = self._format_context(context)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        if template:
            # Convert a {context}/{query} template to $context/$query safely
            # by swapping curly placeholders -> dollar style once.
            # (This avoids Python .format() brace parsing.)
            tpl = template.replace("{context}", "$context").replace("{query}", "$query")
            return Template(tpl).safe_substitute(context=context_text, query=query)

        # Default RAG prompt (unchanged except we use context_text)
        prompt = f"""You are answering as of {today}.
        
    Based on the following environmental health information, please answer the user's question.

    Context:
    {context_text}

    User Question: {query}

    Instructions:
    - Provide a comprehensive answer based on the context
    - Cite specific sources and measurements when available
    - If the context doesn't contain enough information, acknowledge this
    - Include practical recommendations when appropriate
    - Use clear, accessible language
    - Prefer the most recent measurements and explicitly state the date/time of any figures you cite.
    - Do not invent dates. If the newest data are older than 24 hours for “current” questions, say so.


    Answer:"""
        return prompt
    
    def _format_context(self, context: List[Dict[str, Any]]) -> str:
        """Format context documents for prompt, including timestamps."""
        formatted = []
        for i, doc in enumerate(context[:5], 1):
            md = doc.get("metadata", {}) or {}
            source = md.get("source", "Unknown")
            doc_type = md.get("type", "document")
            ts = md.get("timestamp") or md.get("date_observed") or md.get("DateObserved") or ""
            ts_str = f" (timestamp: {ts})" if ts else ""
            text = (doc.get("text") or "").strip()
            if len(text) > 500:
                text = text[:500] + "..."
            formatted.append(
                f"Document {i} — {source}/{doc_type}{ts_str}\n{text}\n"
            )
        return "\n".join(formatted)
    
    def _parse_response(self, response: str) -> str:
        """Parse and clean generated response."""
        # Remove any remaining prompt artifacts
        response = response.strip()
        
        # Remove common prefixes
        prefixes_to_remove = ["Answer:", "Response:", "Based on the context,"]
        for prefix in prefixes_to_remove:
            if response.startswith(prefix):
                response = response[len(prefix):].strip()
        
        return response
    
    def _extract_sources(self, context: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract source information from context."""
        sources = []
        
        for doc in context[:5]:  # Top 5 sources
            source_info = {
                "source": doc.get('metadata', {}).get('source', 'Unknown'),
                "title": doc.get('metadata', {}).get('title', 'Untitled'),
                "type": doc.get('metadata', {}).get('type', 'document'),
                "url": doc.get('metadata', {}).get('url', ''),
                "excerpt": doc.get('text', '')[:200] + "..."
            }
            sources.append(source_info)
        
        return sources
    
    def _calculate_confidence(self, answer: str, context: List[Dict[str, Any]]) -> float:
        """Calculate confidence score for generated answer."""
        # Simple heuristic-based confidence
        confidence = 0.5  # Base confidence
        
        # Check if answer acknowledges uncertainty
        uncertainty_phrases = ["i don't know", "uncertain", "not sure", "limited information"]
        if any(phrase in answer.lower() for phrase in uncertainty_phrases):
            confidence -= 0.2
        
        # Check if answer cites sources
        citation_indicators = ["according to", "epa", "cdc", "study", "research", "data shows"]
        citations_found = sum(1 for indicator in citation_indicators if indicator in answer.lower())
        confidence += min(citations_found * 0.1, 0.3)
        
        # Check context relevance (simplified)
        if context:
            confidence += 0.2
        
        return min(max(confidence, 0.0), 1.0)


class EnvironmentalHealthGenerator(ResponseGenerator):
    """Specialized generator for environmental health responses."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Environmental health response templates
        self.templates = {
            "air_quality": """You are analyzing air quality data. Based on the following information:

{context}

Question: {query}

Provide a response that includes:
1. Current air quality status
2. Health implications
3. Recommended actions
4. Vulnerable populations to consider

Response:""",
            
            "water_quality": """You are analyzing water quality data. Based on the following information:

{context}

Question: {query}

Provide a response that includes:
1. Water quality parameters and their levels
2. Comparison to EPA standards
3. Health risks if any
4. Recommended actions

Response:""",
            
            "health_risk": """You are assessing environmental health risks. Based on the following information:

{context}

Question: {query}

Provide a response that includes:
1. Identified health risks
2. Exposure pathways
3. Vulnerable populations
4. Mitigation strategies

Response:""",
            
            "regulatory": """You are explaining environmental regulations. Based on the following information:

{context}

Question: {query}

Provide a response that includes:
1. Relevant regulations and standards
2. Regulatory limits and thresholds
3. Compliance requirements
4. Health basis for the regulations

Response:"""
        }
    
    async def generate_structured(
        self,
        query: str,
        context: List[Dict[str, Any]],
        response_type: str = "auto"
    ) -> GeneratedResponse:
        """
        Generate structured response based on query type.
        
        Args:
            query: User query
            context: Retrieved documents
            response_type: Type of response (auto, air_quality, water_quality, etc.)
        
        Returns:
            GeneratedResponse object
        """
        if response_type == "auto":
            response_type = self._detect_response_type(query)
        
        # Select appropriate template
        template = self.templates.get(response_type)
        
        # Generate response with template
        return await self.generate(query, context, prompt_template=template)
    
    def _detect_response_type(self, query: str) -> str:
        """Detect appropriate response type from query."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ["air", "aqi", "pm2.5", "ozone"]):
            return "air_quality"
        elif any(word in query_lower for word in ["water", "drinking", "contamination"]):
            return "water_quality"
        elif any(word in query_lower for word in ["health", "risk", "exposure", "effects"]):
            return "health_risk"
        elif any(word in query_lower for word in ["regulation", "standard", "limit", "epa"]):
            return "regulatory"
        else:
            return "general"
    
    async def generate_with_citations(
        self,
        query: str,
        context: List[Dict[str, Any]],
        realtime: Optional[Dict[str, Any]] = None,
    ) -> GeneratedResponse:
        """Generate response with inline citations and correct 'today' gating."""
        # ---- intent + realtime availability ----
        q_lower = (query or "").lower()
        wants_rt = _wants_realtime(query)

        # Only treat as tap-water if explicit
        tapish = any(k in q_lower for k in ("tap", "drinking", "faucet", "sink", "potable", "my tap"))
        surfaceish = (("water" in q_lower or "river" in q_lower or "lake" in q_lower or
                       "stream" in q_lower or "surface" in q_lower) and not tapish)
        airish = any(k in q_lower for k in ("air", "aqi", "pm", "ozone", "pm2.5"))

        have_rt_air = _has_live_realtime((realtime or {}).get("air"))
        have_rt_surface = _has_live_realtime((realtime or {}).get("water_surface"))
        have_rt_tap = _has_live_realtime((realtime or {}).get("tap"))

        guard_lines = []
        if wants_rt:
            if tapish and not have_rt_tap:
                guard_lines.append(
                    "We don’t have live tap-water data for this location yet. "
                    "Your utility’s Consumer Confidence Report (CCR) is the authoritative source."
                )
            if surfaceish and not have_rt_surface:
                guard_lines.append(
                    "We don’t have live surface-water measurements in the context for this location. "
                    "I’ll list nearby EPA WQP monitoring sites and how to check recent readings."
                )
            if airish and not have_rt_air:
                guard_lines.append(
                    "We don’t have live air measurements in the context for this exact location; "
                    "treat any air figures as general guidance."
                )
        guard_text = "\n".join(guard_lines).strip()

        # ---- build prompt with hard guardrails against irrelevant agencies ----
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        wants_rt = any(t in (query or "").lower() for t in {"today","now","right now","current","as of today"})
        has_live = False
        if isinstance(realtime, dict):
            # consider any non-empty realtime bucket as "live"
            has_live = any(bool(v) for v in realtime.values())

        guardrail = ""
        if wants_rt and not has_live:
            guardrail = (
                "IMPORTANT:\n"
                "- The user asked for current/today data, but no live payloads are present.\n"
                "- Do NOT invent 'today' numbers.\n"
                "- Say: \"We don’t have live data for this right now.\" Then give safe, evergreen guidance and where to check.\n"
            )
            
        prompt = f"""You are answering as of {today}.

        Based on the following environmental health information, answer the user's question with inline citations.

        Context with Citations:
        {self._format_context_with_numbers(context)}

        {guardrail}
        User Question: {query}

        Instructions:
        - Provide a comprehensive answer with inline citations [1], [2], etc.
        - Each factual claim should have a citation
        - If information conflicts between sources, note this

        Answer with citations:"""

        # Generate using the same model/pipeline but a custom prompt
        response = await self.generate(query, context, prompt_template=prompt)

        # Number the sources so UI can show [n]
        response.sources = [
            {**source, "citation_number": i}
            for i, source in enumerate(response.sources, 1)
        ]
        return response
    
    def _format_context_with_numbers(self, context: List[Dict[str, Any]]) -> str:
        """Format context with citation numbers."""
        formatted = []
        
        for i, doc in enumerate(context[:5], 1):
            source = doc.get('metadata', {}).get('source', 'Unknown')
            text = doc.get('text', '')
            
            if len(text) > 500:
                text = text[:500] + "..."
            
            formatted.append(f"""[{i}] Source: {source}
{text}
""")
        
        return "\n".join(formatted)