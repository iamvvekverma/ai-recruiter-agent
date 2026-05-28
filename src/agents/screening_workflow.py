"""Main orchestration workflow for the screening agent."""

import asyncio
import time
from typing import List, Optional
from uuid import uuid4

from src.config import settings
from src.models import (
    ScreeningRequest, ScreeningResponse, CandidateEvaluation,
    JobDescription, ResumeText
)
from src.parsers.resume_parser import ResumeParser
from src.rag.faiss_engine import FAISSEngine
from src.agents.evaluation_chain import EvaluationChain
from src.agents.ranking_agent import RankingAgent
from src.utils.logger import logger
from src.utils.helpers import generate_request_id, generate_candidate_id, batch_iterate


class ScreeningWorkflow:
    """End-to-end candidate screening workflow orchestrator."""
    
    def __init__(self):
        """Initialize workflow components."""
        self.parser = ResumeParser()
        self.rag_engine = FAISSEngine()
        self.evaluator = EvaluationChain()
        self.ranker = RankingAgent(
            min_score_threshold=settings.min_match_score,
            max_results=settings.max_candidates_per_batch
        )
    
    async def screen_candidates(
        self,
        request: ScreeningRequest
    ) -> ScreeningResponse:
        """
        Execute full screening workflow for batch of candidates.
        
        Args:
            request: ScreeningRequest with JD and resume list
            
        Returns:
            ScreeningResponse with ranked results
        """
        start_time = time.time()
        request_id = generate_request_id()
        
        logger.info(f"Starting screening workflow | request_id={request_id} | candidates={len(request.resumes)}")
        
        results = []
        errors = []
        
        # Process candidates in batches to manage API rate limits
        batch_size = 5  # Conservative for LLM API calls
        for batch in batch_iterate(request.resumes, batch_size):
            batch_tasks = []
            for resume in batch:
                task = self._process_single_candidate(
                    request_id=request_id,
                    job_description=request.job_description,
                    resume=resume,
                    enable_rag=request.enable_rag,
                    return_details=request.return_detailed_analysis
                )
                batch_tasks.append(task)
            
            # Execute batch concurrently
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            
            # Separate successes and errors
            for i, result in enumerate(batch_results):
                if isinstance(result, Exception):
                    errors.append({
                        "candidate_index": i,
                        "error": str(result),
                        "type": type(result).__name__
                    })
                    logger.error(f"Candidate {i} failed: {result}")
                elif result:
                    results.append(result)
            
            # Small delay between batches to respect rate limits
            if len(request.resumes) > batch_size:
                await asyncio.sleep(0.5)
        
        # Rank and filter results
        ranked = self.ranker.rank_candidates(
            evaluations=results,
            job_description=request.job_description
        )
        
        # Calculate summary statistics
        processing_time = time.time() - start_time
        avg_score = sum(e.overall_score for e in results) / len(results) if results else None
        
        response = ScreeningResponse(
            request_id=request_id,
            total_processed=len(request.resumes),
            successful=len(results),
            failed=len(errors),
            candidates=ranked,
            average_score=round(avg_score, 2) if avg_score else None,
            recommended_count=sum(1 for e in results if e.recommended_for_interview),
            processing_time_seconds=round(processing_time, 2),
            errors=errors
        )
        
        logger.info(
            f"Screening complete | request_id={request_id} | "
            f"processed={response.total_processed} | "
            f"success={response.successful} | "
            f"time={response.processing_time_seconds}s"
        )
        
        return response
    
    async def _process_single_candidate(
        self,
        request_id: str,
        job_description: JobDescription,
        resume: ResumeText,
        enable_rag: bool,
        return_details: bool
    ) -> Optional[CandidateEvaluation]:
        """Process individual candidate through evaluation pipeline."""
        candidate_id = generate_candidate_id(
            name=resume.candidate_name,
            email=resume.contact_email
        )
        
        # Optional: Enhance with RAG
        if enable_rag and resume.extracted_skills:
            rag_enhancement = self.rag_engine.enhance_with_rag(
                candidate_text=resume.raw_text[:2000],
                jd_requirements=job_description.required_skills + job_description.preferred_skills,
                existing_skills=resume.extracted_skills
            )
            if rag_enhancement.get("enhanced"):
                resume.extracted_skills = rag_enhancement["enhanced_skills"]
                logger.debug(f"RAG enhanced skills for {candidate_id}")
        
        # Evaluate with LLM chain
        evaluation = await self.evaluator.evaluate_candidate(
            job_description=job_description,
            resume=resume,
            candidate_id=candidate_id,
            return_reasoning=return_details
        )
        
        return evaluation
    
    async def index_candidate_for_rag(
        self,
        resume: ResumeText,
        candidate_id: Optional[str] = None
    ) -> str:
        """Add a candidate to the FAISS index for future RAG queries."""
        cid = candidate_id or generate_candidate_id(
            name=resume.candidate_name,
            email=resume.contact_email
        )
        
        self.rag_engine.add_candidates([{
            'id': cid,
            'name': resume.candidate_name,
            'skills': resume.extracted_skills,
            'skills_text': ", ".join(resume.extracted_skills),
            'experience_years': resume.total_experience_years
        }])
        
        # Persist index periodically
        self.rag_engine.save_index()
        
        logger.info(f"Indexed candidate {cid} for RAG")
        return cid
