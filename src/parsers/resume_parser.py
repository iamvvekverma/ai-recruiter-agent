"""Resume parsing module supporting multiple file formats."""

import io
import re
from typing import Optional, Dict, Any, List
from pathlib import Path

from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup

from src.models import ResumeText
from src.utils.logger import logger
from src.utils.helpers import normalize_text, extract_years_from_text


class ResumeParser:
    """Multi-format resume parser with skill extraction."""
    
    # Common skill keywords for extraction
    SKILL_KEYWORDS = {
        'languages': [
            'python', 'java', 'javascript', 'typescript', 'go', 'rust', 'scala',
            'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin', 'r', 'sql'
        ],
        'frameworks': [
            'django', 'flask', 'fastapi', 'spring', 'react', 'vue', 'angular',
            'express', 'next.js', 'pytorch', 'tensorflow', 'pandas', 'numpy'
        ],
        'tools': [
            'docker', 'kubernetes', 'jenkins', 'git', 'aws', 'azure', 'gcp',
            'terraform', 'ansible', 'linux', 'postgresql', 'mongodb', 'redis'
        ],
        'methodologies': [
            'agile', 'scrum', 'tdd', 'ci/cd', 'microservices', 'rest', 'graphql'
        ]
    }
    
    @classmethod
    def parse_file(cls, file_path: Union[str, Path], file_type: Optional[str] = None) -> ResumeText:
        """Parse a resume file and extract structured content."""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Resume file not found: {file_path}")
        
        # Auto-detect file type if not specified
        if not file_type:
            file_type = file_path.suffix.lower().lstrip('.')
        
        # Read file content based on type
        if file_type == 'pdf':
            raw_text = cls._parse_pdf(file_path)
        elif file_type == 'docx':
            raw_text = cls._parse_docx(file_path)
        elif file_type == 'html':
            raw_text = cls._parse_html(file_path)
        elif file_type == 'txt':
            raw_text = cls._parse_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        return cls._process_raw_text(raw_text)
    
    @classmethod
    def parse_text(cls, text: str, metadata: Optional[Dict] = None) -> ResumeText:
        """Parse raw resume text directly."""
        return cls._process_raw_text(text, metadata)
    
    @staticmethod
    def _parse_pdf(file_path: Path) -> str:
        """Extract text from PDF file."""
        try:
            reader = PdfReader(file_path)
            text_parts = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            return '\n'.join(text_parts)
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            raise
    
    @staticmethod
    def _parse_docx(file_path: Path) -> str:
        """Extract text from DOCX file."""
        try:
            doc = Document(file_path)
            return '\n'.join([para.text for para in doc.paragraphs])
        except Exception as e:
            logger.error(f"Error parsing DOCX {file_path}: {e}")
            raise
    
    @staticmethod
    def _parse_html(file_path: Path) -> str:
        """Extract text from HTML file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')
            # Remove script and style elements
            for element in soup(['script', 'style']):
                element.decompose()
            return soup.get_text(separator='\n', strip=True)
        except Exception as e:
            logger.error(f"Error parsing HTML {file_path}: {e}")
            raise
    
    @staticmethod
    def _parse_txt(file_path: Path) -> str:
        """Read plain text file."""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    @classmethod
    def _process_raw_text(cls, raw_text: str, metadata: Optional[Dict] = None) -> ResumeText:
        """Process raw text into structured ResumeText model."""
        normalized = normalize_text(raw_text)
        
        # Extract candidate name (simple heuristic)
        candidate_name = cls._extract_name(normalized)
        
        # Extract contact information
        email = cls._extract_email(normalized)
        phone = cls._extract_phone(normalized)
        
        # Section the content
        sections = cls._segment_sections(raw_text)
        
        # Extract skills
        extracted_skills = cls._extract_skills(normalized)
        
        # Extract work experience summary
        work_experience = cls._extract_experience(sections.get('experience', ''))
        
        # Calculate total experience
        total_exp = extract_years_from_text(sections.get('experience', ''))
        
        return ResumeText(
            candidate_name=candidate_name,
            contact_email=email,
            contact_phone=phone,
            raw_text=raw_text,
            sections=sections,
            extracted_skills=extracted_skills,
            work_experience=work_experience,
            total_experience_years=total_exp
        )
    
    @staticmethod
    def _extract_name(text: str) -> Optional[str]:
        """Extract candidate name using heuristics."""
        # Look for name at beginning of document
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        if lines:
            first_line = lines[0]
            # Skip if it looks like a title or email
            if not any(x in first_line.lower() for x in ['@', 'resume', 'cv', 'curriculum']):
                if 2 <= len(first_line.split()) <= 4 and len(first_line) < 50:
                    return first_line
        return None
    
    @staticmethod
    def _extract_email(text: str) -> Optional[str]:
        """Extract email address using regex."""
        pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        match = re.search(pattern, text)
        return match.group(0) if match else None
    
    @staticmethod
    def _extract_phone(text: str) -> Optional[str]:
        """Extract phone number using regex."""
        patterns = [
            r'\+?[\d\s\-\(\)]{10,}',
            r'\(\d{3}\)\s*\d{3}[\-\s]?\d{4}',
            r'\d{3}[\-\.\s]?\d{3}[\-\.\s]?\d{4}'
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(0)
        return None
    
    @staticmethod
    def _segment_sections(text: str) -> Dict[str, str]:
        """Segment resume text into logical sections."""
        sections = {}
        text_lower = text.lower()
        
        # Define section markers
        markers = {
            'experience': [r'work experience', r'professional experience', r'employment', r'experience:'],
            'education': [r'education', r'academic background', r'degrees', r'education:'],
            'skills': [r'technical skills', r'skills', r'competencies', r'skills:'],
            'summary': [r'professional summary', r'summary', r'profile', r'about'],
            'certifications': [r'certifications', r'licenses', r'credentials']
        }
        
        lines = text.split('\n')
        current_section = 'header'
        section_content = {section: [] for section in ['header', *markers.keys()]}
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue
                
            # Check if this line starts a new section
            matched = False
            for section, patterns in markers.items():
                if any(re.search(p, line_lower := line_stripped.lower()) for p in patterns):
                    current_section = section
                    matched = True
                    break
            
            if not matched:
                section_content[current_section].append(line_stripped)
        
        # Compile sections
        for section, content in section_content.items():
            if content:
                sections[section] = '\n'.join(content)
        
        return sections
    
    @classmethod
    def _extract_skills(cls, text: str) -> List[str]:
        """Extract skills from text using keyword matching."""
        found_skills = set()
        text_lower = text.lower()
        
        for category, keywords in cls.SKILL_KEYWORDS.items():
            for skill in keywords:
                # Match whole words only, case-insensitive
                if re.search(rf'\b{re.escape(skill)}\b', text_lower):
                    # Return in title case for consistency
                    found_skills.add(skill.title())
        
        return sorted(list(found_skills))
    
    @staticmethod
    def _extract_experience(experience_text: str) -> List[Dict[str, Any]]:
        """Extract structured work experience entries."""
        # Simple implementation - can be enhanced with NER
        if not experience_text:
            return []
        
        # Split by common delimiters
        entries = re.split(r'\n\s*\n|(?=\n[A-Z][a-z]+\s+\d{4})', experience_text)
        
        experiences = []
        for entry in entries:
            if len(entry.strip()) > 20:  # Filter short entries
                experiences.append({
                    'raw_text': entry.strip(),
                    # Could add NER-based extraction here
                })
        
        return experiences[:10]  # Limit to recent 10 roles
