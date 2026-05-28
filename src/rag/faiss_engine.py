"""FAISS-based RAG engine for semantic skill matching."""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.utils.logger import logger


class FAISSEngine:
    """Semantic search engine using FAISS for candidate skill matching."""
    
    def __init__(self, index_path: Optional[Path] = None):
        """Initialize the FAISS engine with embedding model."""
        self.index_path = index_path or settings.faiss_index_path
        self.index_file = self.index_path / settings.faiss_index_name
        self.metadata_file = self.index_path / "metadata.pkl"
        
        # Load embedding model
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self.embedder = SentenceTransformer(
            settings.embedding_model,
            device=settings.embedding_device
        )
        
        self.index = None
        self.metadata: Dict[str, Dict] = {}
        self._load_or_create_index()
    
    def _load_or_create_index(self):
        """Load existing index or create new one."""
        if self.index_file.exists() and self.metadata_file.exists():
            try:
                self._load_index()
                logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
                return
            except Exception as e:
                logger.warning(f"Failed to load index: {e}. Creating new index.")
        
        self._create_new_index()
    
    def _create_new_index(self):
        """Create a new FAISS index."""
        embedding_dim = self.embedder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.metadata = {}
        logger.info(f"Created new FAISS index with dimension {embedding_dim}")
    
    def _load_index(self):
        """Load existing FAISS index and metadata."""
        self.index = faiss.read_index(str(self.index_file))
        with open(self.metadata_file, 'rb') as f:
            self.metadata = pickle.load(f)
    
    def save_index(self):
        """Persist index and metadata to disk."""
        self.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_file))
        with open(self.metadata_file, 'wb') as f:
            pickle.dump(self.metadata, f)
        logger.info(f"Saved FAISS index with {self.index.ntotal} vectors")
    
    def add_candidates(self, candidates: List[Dict[str, str]]):
        """
        Add candidate skills to the vector index.
        
        Args:
            candidates: List of dicts with 'id', 'skills_text', and optional metadata
        """
        if not candidates:
            return
        
        # Extract skill texts for embedding
        skill_texts = [cand.get('skills_text', '') for cand in candidates]
        
        # Generate embeddings
        embeddings = self.embedder.encode(
            skill_texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        # Add to FAISS index
        start_idx = self.index.ntotal
        self.index.add(embeddings.astype('float32'))
        
        # Store metadata
        for i, cand in enumerate(candidates):
            idx = start_idx + i
            self.metadata[str(idx)] = {
                'candidate_id': cand.get('id'),
                'candidate_name': cand.get('name'),
                'skills': cand.get('skills', []),
                'raw_text': cand.get('skills_text', '')
            }
        
        logger.info(f"Added {len(candidates)} candidates to index")
    
    def search_similar_skills(
        self, 
        query_skills: List[str], 
        top_k: Optional[int] = None
    ) -> List[Tuple[str, float, Dict]]:
        """
        Search for candidates with similar skills.
        
        Returns:
            List of tuples: (candidate_id, similarity_score, metadata)
        """
        if self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return []
        
        top_k = top_k or settings.max_candidates_retrieved
        
        # Create query embedding from skill list
        query_text = ", ".join(query_skills)
        query_embedding = self.embedder.encode(
            [query_text],
            convert_to_numpy=True
        ).astype('float32')
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS padding
                continue
            
            # Convert L2 distance to similarity score (0-1)
            similarity = 1 / (1 + dist)
            
            meta = self.metadata.get(str(idx), {})
            results.append((meta.get('candidate_id'), float(similarity), meta))
        
        return results
    
    def enhance_with_rag(
        self, 
        candidate_text: str, 
        jd_requirements: List[str],
        existing_skills: List[str]
    ) -> Dict[str, any]:
        """
        Use RAG to enhance candidate evaluation with semantic context.
        
        Returns:
            Enhancement suggestions and additional matched skills
        """
        if not settings.enable_rag_enhancement:
            return {"enhanced": False}
        
        # Search for similar candidates in index
        similar = self.search_similar_skills(jd_requirements, top_k=5)
        
        if not similar:
            return {"enhanced": False, "reason": "no_similar_candidates"}
        
        # Extract insights from similar high-performing candidates
        enhanced_skills = set(existing_skills)
        contextual_evidence = []
        
        for cand_id, score, meta in similar:
            if score > 0.7:  # Threshold for relevance
                # Suggest skills from similar candidates
                for skill in meta.get('skills', []):
                    if skill not in existing_skills and any(
                        req.lower() in skill.lower() for req in jd_requirements
                    ):
                        enhanced_skills.add(skill)
                        contextual_evidence.append(
                            f"Similar candidate {cand_id} has {skill} (similarity: {score:.2f})"
                        )
        
        return {
            "enhanced": True,
            "original_skills": existing_skills,
            "enhanced_skills": list(enhanced_skills),
            "newly_matched": list(enhanced_skills - set(existing_skills)),
            "contextual_evidence": contextual_evidence[:3],  # Limit evidence
            "similar_candidates": [
                {"id": cid, "similarity": sim} 
                for cid, sim, _ in similar[:3]
            ]
        }
    
    def clear_index(self):
        """Clear all data from the index."""
        self._create_new_index()
        logger.info("Cleared FAISS index")
