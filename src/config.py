"""Application configuration management using Pydantic Settings."""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # OpenAI Configuration
    openai_api_key: str
    openai_model: str = "gpt-4-turbo"
    openai_temperature: float = 0.1
    openai_max_tokens: int = 4096
    
    # Embedding Configuration
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    
    # FAISS Configuration
    faiss_index_path: Path = Path("./data/vector_index")
    faiss_index_name: str = "candidate_skills.index"
    max_candidates_retrieved: int = 10
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    api_docs_url: str = "/docs"
    
    # Screening Configuration
    min_match_score: float = 0.6
    max_candidates_per_batch: int = 50
    enable_rag_enhancement: bool = True
    
    # File Paths
    base_dir: Path = Path(__file__).parent.parent
    data_dir: Path = base_dir / "data"
    logs_dir: Path = base_dir / "logs"
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[Path] = Path("./logs/app.log")
    
    def __post_init__(self):
        """Create necessary directories after initialization."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_index_path.parent.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
