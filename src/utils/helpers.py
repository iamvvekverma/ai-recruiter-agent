"""Utility helper functions."""

import hashlib
import uuid
import re
from typing import List, Optional, Union
from datetime import datetime

from src.config import settings


def generate_request_id() -> str:
    """Generate a unique request identifier."""
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    random_part = uuid.uuid4().hex[:8]
    return f"req_{timestamp}_{random_part}"


def generate_candidate_id(name: Optional[str] = None, email: Optional[str] = None) -> str:
    """Generate a deterministic candidate ID from identifying information."""
    identifier = f"{name or ''}:{email or ''}:{uuid.uuid4().hex}"
    return f"cand_{hashlib.sha256(identifier.encode()).hexdigest()[:12]}"


def normalize_text(text: str) -> str:
    """Clean and normalize text for processing."""
    if not text:
        return ""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,;:!?@#$%&*()\-+=/\\]', ' ', text)
    return text.strip()


def extract_years_from_text(text: str) -> Optional[float]:
    """Extract years of experience from text using pattern matching."""
    if not text:
        return None
    
    # Patterns to match experience mentions
    patterns = [
        r'(\d+(?:\.\d+)?)\s*[+-]?\s*years?',
        r'(\d+(?:\.\d+)?)\s*[+-]?\s*yrs?',
        r'experience[:\s]+(\d+(?:\.\d+)?)',
        r'(\d+(?:\.\d+)?)\s+year\s+of\s+experience',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue
    return None


def calculate_weighted_score(
    base_score: float,
    skill_matches: int,
    total_required: int,
    bonus_count: int,
    experience_factor: float = 1.0
) -> float:
    """Calculate weighted overall score from multiple factors."""
    if total_required == 0:
        return min(10.0, base_score + bonus_count * 0.3)
    
    # Skill match component (60% weight)
    skill_component = (skill_matches / total_required) * 6.0
    
    # Base LLM evaluation component (30% weight)
    base_component = base_score * 0.3
    
    # Bonus skills component (10% weight, capped)
    bonus_component = min(1.0, bonus_count * 0.2)
    
    # Apply experience factor
    total = (skill_component + base_component + bonus_component) * experience_factor
    
    return round(min(10.0, max(0.0, total)), 2)


def batch_iterate(items: List, batch_size: int):
    """Yield successive batches from a list."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def safe_get(d: dict, *keys, default=None):
    """Safely get nested dictionary values."""
    for key in keys:
        try:
            d = d[key]
        except (KeyError, IndexError, TypeError, AttributeError):
            return default
    return d
