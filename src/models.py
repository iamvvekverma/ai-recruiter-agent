"""Pydantic models for API requests/responses and internal data structures."""

from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field, field_validator, ConfigDict


class ResumeSource(str, Enum):
    """Supported resume file formats."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    HTML = "html"


class SkillMatch(BaseModel):
    """Represents a matched skill with confidence score."""
    skill: str = Field(..., description="The matched skill name")
    required: bool = Field(..., description="Whether this skill was required in JD")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Match confidence score")
    evidence: Optional[str] = Field(None, description="Text evidence from resume")
    
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "skill": "Python",
            "required": True,
            "confidence": 0.95,
            "evidence": "5 years experience with Python development"
        }
    })


class CandidateEvaluation(BaseModel):
    """Structured evaluation result for a single candidate."""
    candidate_id: str = Field(..., description="Unique identifier for candidate")
    candidate_name: Optional[str] = Field(None, description="Candidate's full name")
    overall_score: float = Field(..., ge=0.0, le=10.0, description="Overall match score 0-10")
    jd_alignment: float = Field(..., ge=0.0, le=1.0, description="JD alignment percentage")
    
    # Skill breakdown
    matched_skills: List[SkillMatch] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    bonus_skills: List[str] = Field(default_factory=list)
    
    # Experience analysis
    years_experience: Optional[float] = None
    relevant_experience_summary: Optional[str] = None
    
    # Qualification flags
    meets_minimum_requirements: bool = Field(..., description="Passes minimum threshold")
    recommended_for_interview: bool = Field(..., description="Recruiter recommendation")
    
    # Metadata
    processing_timestamp: datetime = Field(default_factory=datetime.utcnow)
    model_version: str = Field(default="v1.0", description="Screening model version")
    
    # Raw data (optional for debugging)
    raw_extraction: Optional[Dict[str, Any]] = Field(None, exclude=True)
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "cand_12345",
                "candidate_name": "Jane Doe",
                "overall_score": 8.5,
                "jd_alignment": 0.87,
                "matched_skills": [
                    {"skill": "Python", "required": True, "confidence": 0.95}
                ],
                "missing_skills": ["Kubernetes"],
                "bonus_skills": ["AWS Certified"],
                "meets_minimum_requirements": True,
                "recommended_for_interview": True
            }
        }
    )


class JobDescription(BaseModel):
    """Parsed job description input."""
    title: str = Field(..., description="Job title")
    company: Optional[str] = Field(None, description="Company name")
    description_text: str = Field(..., min_length=50, description="Full JD text")
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    min_experience_years: Optional[float] = Field(None, ge=0)
    location: Optional[str] = None
    employment_type: Optional[str] = None
    
    @field_validator('required_skills', 'preferred_skills')
    @classmethod
    def normalize_skills(cls, v: List[str]) -> List[str]:
        """Normalize skill names to title case and remove duplicates."""
        return list(dict.fromkeys([skill.strip().title() for skill in v if skill.strip()]))


class ResumeText(BaseModel):
    """Parsed resume content."""
    candidate_name: Optional[str] = None
    contact_email: Optional[str] = None
    contact_phone: Optional[str] = None
    raw_text: str = Field(..., description="Full extracted text")
    sections: Dict[str, str] = Field(default_factory=dict, description="Sectioned content")
    extracted_skills: List[str] = Field(default_factory=list)
    work_experience: List[Dict[str, Any]] = Field(default_factory=list)
    education: List[Dict[str, Any]] = Field(default_factory=list)
    total_experience_years: Optional[float] = None


class ScreeningRequest(BaseModel):
    """API request model for candidate screening."""
    job_description: JobDescription
    resumes: List[ResumeText] = Field(..., min_items=1, max_items=50)
    enable_rag: bool = Field(default=True, description="Use RAG enhancement")
    return_detailed_analysis: bool = Field(default=False, description="Include verbose reasoning")
    
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "job_description": {
                "title": "Senior Python Engineer",
                "description_text": "We are seeking a Senior Python Engineer...",
                "required_skills": ["Python", "FastAPI", "PostgreSQL"],
                "preferred_skills": ["AWS", "Docker", "Kubernetes"],
                "min_experience_years": 5
            },
            "resumes": [
                {
                    "candidate_name": "John Smith",
                    "raw_text": "Experienced Python developer with 6 years...",
                    "extracted_skills": ["Python", "Django", "AWS"]
                }
            ]
        }
    })


class ScreeningResponse(BaseModel):
    """API response model for batch screening results."""
    request_id: str = Field(..., description="Unique request identifier")
    total_processed: int = Field(..., description="Number of resumes processed")
    successful: int = Field(..., description="Successfully screened candidates")
    failed: int = Field(..., description="Failed to process candidates")
    
    # Ranked results
    candidates: List[CandidateEvaluation] = Field(
        default_factory=list, 
        description="Evaluated candidates sorted by score descending"
    )
    
    # Summary statistics
    average_score: Optional[float] = None
    recommended_count: int = Field(default=0)
    processing_time_seconds: float = Field(..., description="Total processing duration")
    
    # Errors (if any)
    errors: List[Dict[str, Any]] = Field(default_factory=list)
    
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "request_id": "req_abc123",
            "total_processed": 10,
            "successful": 9,
            "failed": 1,
            "candidates": [...],
            "average_score": 7.2,
            "recommended_count": 4,
            "processing_time_seconds": 45.3
        }
    })


class HealthCheckResponse(BaseModel):
    """Health check endpoint response."""
    status: str = "healthy"
    version: str = "1.0.0"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    services: Dict[str, bool] = Field(
        default_factory=lambda: {"openai_api": True, "faiss_index": True}
    )
