"""LangChain-based evaluation chain for candidate scoring."""

import json
import re
from typing import Optional, Dict, Any, List
from tenacity import retry, stop_after_attempt, wait_exponential

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

from src.config import settings
from src.models import CandidateEvaluation, JobDescription, ResumeText, SkillMatch
from src.prompts.templates import create_evaluation_prompt, JSON_OUTPUT_INSTRUCTIONS
from src.utils.logger import logger
from src.utils.helpers import calculate_weighted_score


class EvaluationChain:
    """LLM-powered evaluation chain for candidate-JD matching."""
    
    def __init__(self, model_name: str = None, temperature: float = None):
        """Initialize the evaluation chain with LLM client."""
        self.model_name = model_name or settings.openai_model
        self.temperature = temperature or settings.openai_temperature
        
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=settings.openai_max_tokens,
            api_key=settings.openai_api_key
        )
        
        self.prompt = create_evaluation_prompt()
        self.parser = JsonOutputParser()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    async def evaluate_candidate(
        self,
        job_description: JobDescription,
        resume: ResumeText,
        candidate_id: str,
        return_reasoning: bool = False
    ) -> CandidateEvaluation:
        """
        Evaluate a single candidate against job requirements.
        
        Args:
            job_description: Parsed job description
            resume: Parsed resume content
            candidate_id: Unique identifier for tracking
            return_reasoning: Include detailed reasoning in response
            
        Returns:
            CandidateEvaluation model with structured assessment
        """
        # Prepare prompt variables
        prompt_vars = {
            "job_title": job_description.title,
            "required_skills": "\n".join(f"• {skill}" for skill in job_description.required_skills),
            "preferred_skills": "\n".join(f"• {skill}" for skill in job_description.preferred_skills),
            "min_experience": job_description.min_experience_years or "Not specified",
            "candidate_name": resume.candidate_name or "Not provided",
            "candidate_skills": "\n".join(f"• {skill}" for skill in resume.extracted_skills[:20]),
            "experience_summary": resume.sections.get('experience', '')[:500],
            "total_experience": resume.total_experience_years or "Not specified"
        }
        
        # Add JSON output instructions
        full_prompt = self.prompt.format_prompt(**prompt_vars).to_string()
        full_prompt += f"\n\n{JSON_OUTPUT_INSTRUCTIONS}"
        
        try:
            # Invoke LLM
            response = await self.llm.ainvoke(full_prompt)
            content = response.content
            
            # Parse JSON response
            result = self._parse_llm_response(content)
            
            # Build SkillMatch objects
            matched_skills = []
            for skill_data in result.get('matched_skills', []):
                matched_skills.append(SkillMatch(**skill_data))
            
            # Calculate weighted overall score
            base_score = result.get('overall_score', 5.0)
            weighted_score = calculate_weighted_score(
                base_score=base_score,
                skill_matches=len([s for s in matched_skills if s.required]),
                total_required=len(job_description.required_skills),
                bonus_count=len(result.get('bonus_skills', [])),
                experience_factor=self._calc_experience_factor(
                    resume.total_experience_years,
                    job_description.min_experience_years
                )
            )
            
            # Construct final evaluation
            evaluation = CandidateEvaluation(
                candidate_id=candidate_id,
                candidate_name=resume.candidate_name,
                overall_score=weighted_score,
                jd_alignment=result.get('jd_alignment', 0.0),
                matched_skills=matched_skills,
                missing_skills=result.get('missing_skills', []),
                bonus_skills=result.get('bonus_skills', []),
                years_experience=resume.total_experience_years,
                relevant_experience_summary=result.get('relevant_experience_summary'),
                meets_minimum_requirements=result.get('meets_minimum_requirements', False),
                recommended_for_interview=result.get('recommended_for_interview', False),
                raw_extraction=result if return_reasoning else None
            )
            
            logger.info(f"Evaluated candidate {candidate_id}: score={weighted_score}")
            return evaluation
            
        except OutputParserException as e:
            logger.error(f"Output parsing failed for candidate {candidate_id}: {e}")
            return self._create_fallback_evaluation(candidate_id, resume)
        except Exception as e:
            logger.error(f"Evaluation failed for candidate {candidate_id}: {e}")
            raise
    
    def _parse_llm_response(self, content: str) -> Dict[str, Any]:
        """Parse and validate LLM JSON response."""
        # Extract JSON from potential markdown wrapping
        json_match = re.search(r'```(?:json)?\s*({.*?})\s*```', content, re.DOTALL)
        if json_match:
            content = json_match.group(1)
        else:
            # Try to find JSON object directly
            start = content.find('{')
            end = content.rfind('}') + 1
            if start >= 0 and end > start:
                content = content[start:end]
        
        try:
            result = json.loads(content)
            # Validate required fields
            required = ['overall_score', 'jd_alignment', 'meets_minimum_requirements']
            for field in required:
                if field not in result:
                    raise ValueError(f"Missing required field: {field}")
            return result
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}\nContent preview: {content[:200]}")
            raise OutputParserException(f"Invalid JSON response: {e}")
    
    def _calc_experience_factor(
        self, 
        candidate_exp: Optional[float], 
        required_exp: Optional[float]
    ) -> float:
        """Calculate experience multiplier factor."""
        if not required_exp:
            return 1.0
        if not candidate_exp:
            return 0.7  # Penalty for missing experience data
        if candidate_exp >= required_exp:
            return min(1.2, 1.0 + (candidate_exp - required_exp) * 0.05)
        return max(0.5, candidate_exp / required_exp)
    
    def _create_fallback_evaluation(
        self, 
        candidate_id: str, 
        resume: ResumeText
    ) -> CandidateEvaluation:
        """Create minimal evaluation when LLM parsing fails."""
        return CandidateEvaluation(
            candidate_id=candidate_id,
            candidate_name=resume.candidate_name,
            overall_score=5.0,  # Neutral score
            jd_alignment=0.5,
            matched_skills=[],
            missing_skills=[],
            bonus_skills=resume.extracted_skills[:5],
            meets_minimum_requirements=False,
            recommended_for_interview=False,
            raw_extraction={"error": "llm_parsing_failed"}
        )
