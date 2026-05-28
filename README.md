# 🤖 AI Recruitment Profile Screener

> LLM-powered candidate screening agent with RAG enhancement, built with OpenAI API, LangChain, FAISS, and FastAPI.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-009688.svg)](https://fastapi.tiangolo.com)

## ✨ Features

- 🔍 **Multi-format Resume Parsing**: PDF, DOCX, TXT, HTML support with skill extraction
- 🎯 **Prompt-Engineered Evaluation**: Structured LLM chains for consistent candidate scoring
- 🧠 **RAG Enhancement**: FAISS vector store for semantic skill matching against historical candidates
- 📊 **Structured Output**: JSON responses with skill matches, scores, and recruiter recommendations
- ⚡ **Batch Processing**: FastAPI endpoint supporting up to 50 candidates per request
- 🔌 **ATS Integration Ready**: RESTful API designed for CRM/ATS system integration

## 🏗️ Architecture
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Resume Files  │────▶│  Resume Parser   │────▶│  Structured     │
│  (PDF/DOCX/TXT) │     │  • Text Extract  │     │  ResumeText     │
└─────────────────┘     │  • Skill Extract │     └────────┬────────┘
                        └──────────────────┘              │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Job Description│────▶│ Evaluation Chain │◀───▶│  FAISS RAG      │
│  • Skills       │     │  • LLM Scoring   │     │  • Semantic     │
│  • Requirements │     │  • JSON Output   │     │    Similarity   │
└─────────────────┘     └────────┬─────────┘     └─────────────────┘
                                 │
                                 ▼
                        ┌─────────────────┐
                        │ Ranking Agent   │
                        │ • Score Sorting │
                        │ • Categorization│
                        └────────┬────────┘
                                 │
                                 ▼
                        ┌─────────────────┐
                        │ FastAPI Response│
                        │ • Ranked JSON   │
                        │ • Summary Stats │
                        └─────────────────┘
