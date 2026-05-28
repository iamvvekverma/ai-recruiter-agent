"""FastAPI dependencies for authentication, rate limiting, etc."""

from fastapi import Header, HTTPException, Request
from typing import Optional


async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Simple API key verification middleware."""
    # In production, use proper auth (OAuth2, JWT, etc.)
    from src.config import settings
    # Allow if no key required (for development)
    if not settings.openai_api_key:
        return
    # Simple check - replace with proper validation
    if x_api_key and x_api_key == settings.openai_api_key:
        return
    raise HTTPException(
        status_code=401,
        detail="Invalid or missing API key"
    )


async def rate_limit_handler(request: Request, call_next):
    """Basic rate limiting middleware (use Redis in production)."""
    # Placeholder: Implement with fastapi-limiter or similar
    return await call_next(request)
