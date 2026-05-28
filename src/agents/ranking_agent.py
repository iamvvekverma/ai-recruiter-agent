"""Agent for ranking and prioritizing evaluated candidates."""

import asyncio
from typing import List, Optional
from operator import attrgetter

from src.models import CandidateEvaluation, JobDescription
from src.utils.logger import logger


class RankingAgent:
    """Sorts and filters candidates based on evaluation results."""
    
    def __init__(
        self,
        min_score_threshold: float = None,
        max_results: int = None
    ):
        self.min_score = min_score_threshold or 0.0
        self.max_results = max_results or 20
    
    def rank_candidates(
        self,
        evaluations: List[CandidateEvaluation],
        job_description: JobDescription,
        sort_by: str = 'overall_score'
    ) -> List[CandidateEvaluation]:
        """
        Rank candidates by specified criteria with filtering.
        
        Args:
            evaluations: List of candidate evaluations
            job_description: Reference JD for context-aware ranking
            sort_by: Field to sort by ('overall_score', 'jd_alignment', etc.)
            
        Returns:
            Sorted and filtered list of evaluations
        """
        # Filter by minimum requirements if specified
        if job_description.min_experience_years:
            evaluations = [
                e for e in evaluations 
                if e.years_experience is None 
                or e.years_experience >= job_description.min_experience_years * 0.8
            ]
        
        # Filter by score threshold
        evaluations = [
            e for e in evaluations 
            if e.overall_score >= self.min_score
        ]
        
        # Sort by primary criterion (descending)
        valid_sort_fields = ['overall_score', 'jd_alignment', 'years_experience']
        if sort_by not in valid_sort_fields:
            logger.warning(f"Invalid sort field '{sort_by}', using 'overall_score'")
            sort_by = 'overall_score'
        
        ranked = sorted(
            evaluations,
            key=attrgetter(sort_by),
            reverse=True
        )
        
        # Apply result limit
        return ranked[:self.max_results]
    
    def categorize_candidates(
        self,
        evaluations: List[CandidateEvaluation]
    ) -> dict:
        """
        Categorize candidates into hiring decision buckets.
        
        Returns:
            Dict with categorized candidate lists
        """
        categories = {
            "strong_hire": [],
            "interview": [],
            "maybe": [],
            "reject": []
        }
        
        for eval in evaluations:
            if eval.overall_score >= 8.5 and eval.recommended_for_interview:
                categories["strong_hire"].append(eval)
            elif eval.overall_score >= 7.0 or eval.recommended_for_interview:
                categories["interview"].append(eval)
            elif eval.overall_score >= 5.0 and eval.meets_minimum_requirements:
                categories["maybe"].append(eval)
            else:
                categories["reject"].append(eval)
        
        return categories
    
    async def generate_ranking_summary(
        self,
        ranked: List[CandidateEvaluation],
        job_title: str
    ) -> str:
        """Generate human-readable ranking summary."""
        if not ranked:
            return "No candidates met the minimum screening criteria."
        
        lines = [
            f"📊 Ranking Summary for: {job_title}",
            f"✅ Total Evaluated: {len(ranked)}",
            f"🎯 Recommended for Interview: {sum(1 for e in ranked if e.recommended_for_interview)}",
            "",
            "Top Candidates:"
        ]
        
        for i, candidate in enumerate(ranked[:5], 1):
            lines.append(
                f"{i}. {candidate.candidate_name or candidate.candidate_id} | "
                f"Score: {candidate.overall_score}/10 | "
                f"Match: {candidate.jd_alignment*100:.0f}% | "
                f"{'✅ Interview' if candidate.recommended_for_interview else '⏭ Review'}"
            )
        
        return "\n".join(lines)
