"""FastAPI route handlers for the screening API."""

from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends, File, UploadFile
from fastapi.responses import JSONResponse
from typing import List, Optional

from src.models import (
    ScreeningRequest, ScreeningResponse, HealthCheckResponse,
    JobDescription, ResumeText
)
from src.agents.screening_workflow import ScreeningWorkflow
from src.parsers.resume_parser import ResumeParser
from src.utils.logger import logger
from src.utils.helpers import generate_request_id

router = APIRouter(prefix="/api/v1", tags=["screening"])


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint for load balancers and monitoring."""
    return HealthCheckResponse()


@router.post("/screen", response_model=ScreeningResponse)
async def screen_candidates(
    request: ScreeningRequest,
    background_tasks: BackgroundTasks
):
    """
    Screen multiple candidates against a job description.
    
    This endpoint processes resumes asynchronously and returns structured evaluations
    ranked by fit score. Supports batch processing up to 50 candidates per request.
    """
    try:
        workflow = ScreeningWorkflow()
        response = await workflow.screen_candidates(request)
        return response
    except Exception as e:
        logger.exception("Screening endpoint error")
        raise HTTPException(
            status_code=500,
            detail=f"Screening failed: {str(e)}"
        )


@router.post("/screen/upload")
async def screen_candidates_from_files(
    background_tasks: BackgroundTasks,
    job_description: str,
    resumes: List[UploadFile] = File(...),
    enable_rag: bool = True,
    return_detailed: bool = False
):
    """
    Screen candidates from uploaded resume files.
    
    Accepts PDF, DOCX, TXT, or HTML files. Files are parsed, evaluated,
    and ranked against the provided job description text.
    """
    if not resumes:
        raise HTTPException(status_code=400, detail="No resume files provided")
    
    if len(resumes) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 files per request")
    
    try:
        # Parse job description (simplified - could enhance with LLM extraction)
        jd = JobDescription(
            title="Position",
            description_text=job_description,
            required_skills=[],  # Could extract with LLM
            preferred_skills=[]
        )
        
        # Parse uploaded resumes
        parsed_resumes = []
        for file in resumes:
            content = await file.read()
            # Save temporarily or process in-memory
            # For demo: parse from bytes
            import tempfile
            import os
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
                tmp.write(content)
                tmp_path = tmp.name
            
            try:
                resume = ResumeParser.parse_file(tmp_path)
                parsed_resumes.append(resume)
            finally:
                os.unlink(tmp_path)
        
        # Create screening request
        request = ScreeningRequest(
            job_description=jd,
            resumes=parsed_resumes,
            enable_rag=enable_rag,
            return_detailed_analysis=return_detailed
        )
        
        # Execute screening
        workflow = ScreeningWorkflow()
        response = await workflow.screen_candidates(request)
        return response
        
    except Exception as e:
        logger.exception("File upload screening error")
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}"
        )


@router.post("/index-candidate")
async def index_candidate_for_rag(resume: ResumeText, candidate_id: Optional[str] = None):
    """Add a candidate to the semantic search index for RAG enhancement."""
    try:
        workflow = ScreeningWorkflow()
        indexed_id = await workflow.index_candidate_for_rag(resume, candidate_id)
        return {"status": "indexed", "candidate_id": indexed_id}
    except Exception as e:
        logger.error(f"Indexing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/candidates/{candidate_id}")
async def get_candidate_evaluation(candidate_id: str):
    """Retrieve a previously computed evaluation (requires persistent storage)."""
    # Placeholder: Implement with database in production
    raise HTTPException(status_code=404, detail="Evaluation lookup not implemented")
