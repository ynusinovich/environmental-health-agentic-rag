"""
Query rewriting module for improving retrieval quality.
Implements multiple rewriting strategies for environmental health queries.
"""

import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import asyncio

import ollama
from loguru import logger


@dataclass
class RewrittenQuery:
    """Container for rewritten query with metadata."""
    original: str
    rewritten: str
    strategy: str
    keywords: List[str]
    expansions: Dict[str, List[str]]
    variants: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "original": self.original,
            "rewritten": self.rewritten,
            "strategy": self.strategy,
            "keywords": self.keywords,
            "expansions": self.expansions,
            "variants": self.variants
        }


def normalize_now(q: str) -> str:
    ql = (q or "").lower()
    if any(w in ql for w in ["now", "today", "current", "right now"]):
        return q.strip() + " (as of today; use the most recent measurements)"
    return q


class QueryRewriter:
    """Base query rewriter with multiple strategies."""
    
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model_name: str = "mistral:7b-instruct-q4_K_M"
    ):
        self.ollama_url = ollama_url
        self.model_name = model_name
        
        # Domain-specific synonyms and expansions
        self.synonyms = {
            "air quality": ["AQI", "air pollution", "air contamination"],
            "water quality": ["water contamination", "water pollution", "drinking water safety"],
            "pm2.5": ["fine particulate matter", "fine particles", "pm 2.5"],
            "pollution": ["contamination", "pollutants", "emissions"],
            "health effects": ["health impacts", "health risks", "health consequences"],
            "safe": ["safety", "acceptable", "within limits", "healthy"],
            "dangerous": ["hazardous", "harmful", "toxic", "unhealthy"],
        }
        # ensure keys are lowercase
        self.synonyms = {k.lower(): v for k, v in self.synonyms.items()}
        
        # Acronym expansions
        self.acronyms = {
            "AQI": "Air Quality Index",
            "EPA": "Environmental Protection Agency",
            "CDC": "Centers for Disease Control",
            "WHO": "World Health Organization",
            "VOC": "Volatile Organic Compounds",
            "MCL": "Maximum Contaminant Level",
            "NAAQS": "National Ambient Air Quality Standards"
        }
    
    async def rewrite(
        self,
        query: str,
        strategy: str = "auto",
        context: Optional[str] = None
    ) -> RewrittenQuery:
        """
        Rewrite query using specified strategy.
        
        Args:
            query: Original query
            strategy: Rewriting strategy (auto, expand, decompose, stepback)
            context: Optional context for rewriting
        
        Returns:
            RewrittenQuery object
        """
        if strategy == "auto":
            strategy = self._select_strategy(query)
        
        # Apply strategy
        if strategy == "expand":
            return await self._expand_query(query)
        elif strategy == "decompose":
            return await self._decompose_query(query)
        elif strategy == "stepback":
            return await self._stepback_query(query)
        elif strategy == "hybrid":
            return await self._hybrid_rewrite(query, context)
        else:
            # Default: simple expansion
            return await self._expand_query(query)
    
    def _select_strategy(self, query: str) -> str:
        """Automatically select best rewriting strategy."""
        query_lower = query.lower()
        
        # Complex questions → decompose
        if any(word in query_lower for word in ["and", "or", "compare", "difference"]):
            return "decompose"
        
        # Specific technical questions → stepback
        if any(word in query_lower for word in ["how", "why", "explain", "what causes"]):
            return "stepback"
        
        # Simple queries → expand
        if len(query.split()) < 5:
            return "expand"
        
        # Default to hybrid
        return "hybrid"
    
    async def _expand_query(self, query: str) -> RewrittenQuery:
        keywords = self._extract_keywords(query)
        expansions = {}
        q_lower = query.lower()
        variants = [normalize_now(query)]  # primary

        # Acronyms -> add an explicit expansion variant
        for acronym, expansion in self.acronyms.items():
            if acronym in query.upper():
                variants.append(query.replace(acronym, f"{acronym} {expansion}"))
                expansions.setdefault(acronym, []).append(expansion)

        # Synonyms -> 1–2 lightweight replacements
        for term, syns in self.synonyms.items():
            if term in q_lower:
                expansions[term] = syns
                for syn in syns[:2]:
                    variants.append(q_lower.replace(term, syn))

        # Keep it short & unique
        seen = set()
        variants = [v for v in variants if not (v in seen or seen.add(v))][:4]

        return RewrittenQuery(
            original=query,
            rewritten=variants[0],
            strategy="expand",
            keywords=keywords,
            expansions=expansions,
            variants=variants,
        )

    async def _decompose_query(self, query: str) -> RewrittenQuery:
        """Decompose complex query into sub-queries and fan out as variants."""
        prompt = f"""Decompose this environmental health question into 2-3 simpler sub-questions:

    Question: {query}

    Sub-questions (one per line):"""

        try:
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt,
                options={"temperature": 0.3, "max_tokens": 150}
            )
            sub_queries = response.get("response", "").strip().split("\n")
            sub_queries = [q.strip("- ").strip() for q in sub_queries if q.strip()][:3]

            # Variants: original first (normalized), then the sub-questions
            variants = [normalize_now(query), *sub_queries]

            # Dedup + cap
            seen = set()
            variants = [v for v in variants if not (v in seen or seen.add(v))][:4]

            return RewrittenQuery(
                original=query,
                rewritten=variants[0],
                strategy="decompose",
                keywords=self._extract_keywords(query),
                expansions={"sub_queries": sub_queries},
                variants=variants,
            )

        except Exception as e:
            logger.error(f"Decomposition failed: {e}")
            return await self._expand_query(query)

    async def _stepback_query(self, query: str) -> RewrittenQuery:
        """Create a broader 'step-back' question and fan out."""
        prompt = f"""Given this specific environmental health question, generate a more general question that would help answer it:

    Specific question: {query}

    General question:"""

        try:
            response = ollama.generate(
                model=self.model_name,
                prompt=prompt,
                options={"temperature": 0.3, "max_tokens": 100}
            )
            general_query = (response.get("response", "") or "").strip()

            variants = [normalize_now(query)]
            if general_query:
                variants.append(general_query)

            # Dedup + cap
            seen = set()
            variants = [v for v in variants if not (v in seen or seen.add(v))][:4]

            return RewrittenQuery(
                original=query,
                rewritten=variants[0],
                strategy="stepback",
                keywords=self._extract_keywords(query),
                expansions={"general": [general_query] if general_query else []},
                variants=variants,
            )

        except Exception as e:
            logger.error(f"Stepback failed: {e}")
            return await self._expand_query(query)

    async def _hybrid_rewrite(self, query: str, context: Optional[str] = None) -> RewrittenQuery:
        """Combine expansion and stepback; union their variants."""
        exp = await self._expand_query(query)      # variants: enriched terms
        sb  = await self._stepback_query(query)    # variants: [original, general]

        # Union variants (original first, then rest)
        combined = [*exp.variants, *sb.variants]

        # If caller provided context, add a contextualized variant (don’t overdo it)
        if context:
            combined.append(f"{normalize_now(query)} {context}")

        # Dedup + cap
        seen = set()
        variants = [v for v in combined if not (v in seen or seen.add(v))][:4]

        # Merge expansions shallowly
        merged_expansions = {}
        for d in (exp.expansions, sb.expansions):
            for k, v in d.items():
                if not v:
                    continue
                merged_expansions.setdefault(k, [])
                for item in v:
                    if item not in merged_expansions[k]:
                        merged_expansions[k].append(item)

        return RewrittenQuery(
            original=query,
            rewritten=variants[0],
            strategy="hybrid",
            keywords=list({*exp.keywords, *sb.keywords})[:5],
            expansions=merged_expansions,
            variants=variants,
        )
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract important keywords from query."""
        # Remove common words
        stopwords = {"the", "a", "an", "is", "are", "what", "how", "when", "where", 
                     "why", "in", "on", "at", "to", "for", "of", "with", "by"}
        
        words = query.lower().split()
        keywords = [w for w in words if w not in stopwords and len(w) > 2]
        
        # Add important environmental terms if present
        env_terms = ["air", "water", "pollution", "health", "quality", "exposure", 
                     "contamination", "toxic", "safe", "epa", "cdc"]
        
        for term in env_terms:
            if term in query.lower() and term not in keywords:
                keywords.append(term)
        
        return keywords[:5]  # Limit to top 5 keywords


class EnvironmentalQueryRewriter(QueryRewriter):
    """Specialized query rewriter for environmental health domain."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Environmental health specific patterns
        self.query_patterns = {
            "location_based": re.compile(r"(in my area|near me|local|my location)", re.I),
            "health_inquiry": re.compile(r"(health|safe|danger|risk|exposure)", re.I),
            "regulatory": re.compile(r"(standard|limit|regulation|guideline|legal)", re.I),
            "real_time": re.compile(r"(current|now|today|real-time|latest)", re.I),
            "comparison": re.compile(r"(compare|versus|vs|difference|better)", re.I)
        }
        
        # Location context
        self.location_terms = {
            "urban": ["city", "urban area", "metropolitan"],
            "industrial": ["industrial area", "factory", "manufacturing"],
            "residential": ["residential area", "neighborhood", "community"],
            "sensitive": ["school", "hospital", "nursing home", "daycare"]
        }
    
    async def rewrite_with_context(
        self,
        query: str,
        user_location: Optional[str] = None,
        time_context: Optional[str] = None,
        health_context: Optional[str] = None
    ) -> RewrittenQuery:
        """Contextual rewrite; still return a variants list."""
        query_type = self._detect_query_type(query)

        parts = [normalize_now(query)]
        keywords = self._extract_keywords(query)
        expansions: Dict[str, List[str]] = {}

        if user_location and query_type == "location_based":
            parts.append(f"location:{user_location}")
            keywords.append(user_location.lower())
            expansions["location"] = [user_location]

        if time_context and query_type == "real_time":
            parts.append(f"time:{time_context}")
            expansions["time"] = [time_context]

        if health_context and query_type == "health_inquiry":
            health_terms = self._expand_health_context(health_context)
            parts.extend(health_terms)
            expansions["health_context"] = health_terms

        if query_type == "regulatory":
            reg_terms = ["EPA standards", "federal regulations", "health guidelines"]
            parts.extend(reg_terms)
            expansions["regulatory"] = reg_terms

        rewritten = " ".join(parts)

        # Minimal variants for contextual mode: original + contextualized form
        variants = [normalize_now(query), rewritten]
        seen = set()
        variants = [v for v in variants if not (v in seen or seen.add(v))]

        return RewrittenQuery(
            original=query,
            rewritten=rewritten,
            strategy="contextual",
            keywords=keywords,
            expansions=expansions,
            variants=variants,
        )

    def _detect_query_type(self, query: str) -> Optional[str]:
        """Detect the type of environmental query."""
        for pattern_name, pattern in self.query_patterns.items():
            if pattern.search(query):
                return pattern_name
        return None
    
    def _expand_health_context(self, health_context: str) -> List[str]:
        """Expand health context into relevant search terms."""
        expansions = []
        context_lower = health_context.lower()
        
        if "asthma" in context_lower or "respiratory" in context_lower:
            expansions.extend(["respiratory effects", "breathing", "lung health"])
        
        if "elderly" in context_lower or "senior" in context_lower:
            expansions.extend(["vulnerable populations", "elderly health", "age-related sensitivity"])
        
        if "children" in context_lower or "child" in context_lower:
            expansions.extend(["pediatric health", "children exposure", "developmental effects"])
        
        if "pregnant" in context_lower:
            expansions.extend(["prenatal exposure", "fetal development", "pregnancy risks"])
        
        if "heart" in context_lower or "cardio" in context_lower:
            expansions.extend(["cardiovascular effects", "heart disease risk", "CVD"])
            
        if "allerg" in context_lower:
            expansions.extend(["allergic reactions", "pollen sensitivity", "immune response"])
        
        return expansions[:3]  # Limit expansions