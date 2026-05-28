"""Application entry point."""

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.api.routes import router as screening_router
from src.utils.logger import logger, setup_logger

# Initialize logging
setup_logger("uvicorn", settings.log_level)

# Create FastAPI app
app = FastAPI(
    title="AI Recruitment Profile Screener",
    description="LLM-powered candidate screening agent with RAG enhancement",
    version="1.0.0",
    docs_url=settings.api_docs_url,
    redoc_url="/redoc"
)

# Add CORS middleware (configure origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(screening_router)


@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup."""
    logger.info(f"🚀 Starting AI Recruitment Agent v1.0.0")
    logger.info(f"📁 Data directory: {settings.data_dir}")
    logger.info(f"🔌 API running on http://{settings.api_host}:{settings.api_port}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup resources on shutdown."""
    logger.info("👋 Shutting down AI Recruitment Agent")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        workers=settings.api_workers,
        log_level=settings.log_level.lower(),
        reload=True  # Disable in production
    )
