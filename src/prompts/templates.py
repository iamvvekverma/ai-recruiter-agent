"""LangChain prompt templates for candidate evaluation."""

from langchain_core.prompts import (
    ChatPromptTemplate, 
    PromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate
)


# System prompt for evaluation agent
EVALUATION_SYSTEM_PROMPT = """You are an expert technical recruiter and hiring manager. 
Your task is to evaluate candidates against job requirements objectively and thoroughly.

Evaluation Guidelines:
1. Score candidates on a scale of 0-10 based on overall fit
2. Identify exact skill matches vs. transferable skills
3. Consider years of experience relative to requirements
4. Flag any red flags or exceptional qualifications
5. Be consistent, fair, and evidence-based in assessments

Always provide structured, actionable feedback that helps recruiters make informed decisions."""


# Main evaluation prompt template
EVALUATION_PROMPT_TEMPLATE = """
### Job Description
**Title:** {job_title}
**Requirements:** 
{required_skills}
**Preferred:** 
{preferred_skills}
**Minimum Experience:** {min_experience} years

### Candidate Profile
**Name:** {candidate_name}
**Extracted Skills:** {candidate_skills}
**Experience Summary:** {experience_summary}
**Total Experience:** {total_experience} years

### Evaluation Task
Analyze this candidate against the job requirements and provide a structured assessment:

1. **Skill Match Analysis**: For each required skill, indicate if matched (with confidence 0.0-1.0) and cite evidence
2. **Experience Assessment**: Does experience level meet requirements? Note any gaps or strengths
3. **Overall Scoring**: Provide a score 0-10 with brief justification
4. **Recommendation**: Should this candidate proceed to interview? (yes/no with reasoning)

Respond ONLY in valid JSON matching this schema:
{{
  "overall_score": float,
  "jd_alignment": float,
  "matched_skills": [{{"skill": str, "required": bool, "confidence": float, "evidence": str}}],
  "missing_skills": [str],
  "bonus_skills": [str],
  "relevant_experience_summary": str,
  "meets_minimum_requirements": bool,
  "recommended_for_interview": bool,
  "reasoning": str
}}
"""


def create_evaluation_prompt() -> ChatPromptTemplate:
    """Create the main evaluation prompt template."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(EVALUATION_SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template(EVALUATION_PROMPT_TEMPLATE)
    ])


# Ranking prompt for comparing multiple candidates
RANKING_PROMPT_TEMPLATE = """
You are ranking {num_candidates} candidates for the position: {job_title}

Job Requirements:
{job_requirements}

Candidate Summaries:
{candidate_summaries}

Rank these candidates from best to worst fit. For each, provide:
1. Rank position (1 = best)
2. Key differentiator vs. other candidates
3. One-sentence hiring recommendation

Respond in JSON format:
{{
  "rankings": [
    {{"candidate_id": str, "rank": int, "differentiator": str, "recommendation": str}}
  ],
  "top_recommendation": str,
  "ranking_rationale": str
}}
"""


# Skill extraction refinement prompt
SKILL_REFINEMENT_PROMPT = """
Extract and normalize technical skills from this resume text.

Focus on:
- Programming languages, frameworks, tools, platforms
- Certifications and methodologies
- Remove duplicates and normalize naming (e.g., "PyTorch" not "pytorch")

Resume Text:
{resume_text}

Return a JSON array of skill strings:
["Skill1", "Skill2", "Skill3"]
"""


def create_skill_refinement_prompt() -> PromptTemplate:
    """Create prompt for skill extraction refinement."""
    return PromptTemplate(
        template=SKILL_REFINEMENT_PROMPT,
        input_variables=["resume_text"]
    )


# Output parser instructions for structured JSON
JSON_OUTPUT_INSTRUCTIONS = """
IMPORTANT: Your response MUST be valid JSON only. 
- No markdown formatting
- No explanatory text before or after
- Use double quotes for all strings
- Ensure all required fields are present
- Use null for optional fields that are unknown

If you cannot provide a complete assessment, return:
{"error": "insufficient_information", "message": "Description of what's missing"}
"""
