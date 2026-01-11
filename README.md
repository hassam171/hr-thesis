# Resume Parsing Thesis Project

This repository contains the implementation of my MSc thesis project
focused on structured resume extraction using large language models.

The objective of this project is to design a robust pipeline that
transforms unstructured resume data (PDF/DOCX) into a structured format
suitable for automated evaluation and scoring.

## Project Structure

- `schemas/`  
  Pydantic models defining the structure of extracted resume data.

- `tests/`  
  Unit and integration tests validating schema correctness.

- `agents/`  
  LLM-based agents responsible for resume extraction and processing.

- `prompts/`  
  Prompt specifications used by LLM-based agents.

- `loaders/`  
  Resume loaders for PDF and DOCX formats.

- `.venv/`  
  Python virtual environment (not tracked in version control).

## Current Status

- Resume extraction schema finalized
- Unit and integration tests implemented
- Project structure established

Further components such as LLM integration, agent orchestration,
and scoring mechanisms will be added incrementally as part of the thesis.
