# Resume Scoring and HR Automation Framework

This repository contains a multi-agent HR automation framework
focused primarily on resume scoring based on JDs. 

The system is designed to support automated, structured, and explainable
evaluation of resumes against job descriptions (JDs) using intelligent agents.

## Project Objective

The objective of this project is to design a multi-agent pipeline for
automated evaluation and scoring of resumes based on job descriptions.

The pipeline is composed of specialized agents, each responsible for
a well-defined task within the HR decision-making process.

### Core Agents (Planned)

- **Extractor Agent**  
  Extracts structured information from unstructured resumes.

- **Scoring Agent**  
  Evaluates candidate profiles against job requirements.

- **Weight Assigning Agent**  
  Dynamically assigns importance weights to different evaluation criteria.

- **Explainable Agent**  
  Generates human-readable explanations for scoring decisions.

- **Bias Detection Agent**  
  Identifies and flags potential bias in scoring outcomes.

Additional domain-specific agents (e.g., financial evaluation agents,
industry-specific assessment agents) may be introduced as the framework
evolves.

## Project Structure

- `schemas/`  
  Pydantic models defining structured data contracts used across the project.

- `tests/`  
  Unit and integration tests used to validate different components of the system.

- `agents/`  
  Intelligent agents responsible for extraction, evaluation, and reasoning.

- `prompts/`  
  Prompt specifications used by agents for structured interaction with LLMs.

- `loaders/`  
  Resume loaders for PDF and DOCX file formats.

- `.venv/`  
  Python virtual environment (not tracked in version control).

## Current Status

- Core resume schema finalized
- Unit and integration testing framework established
- Project structure and version control initialized

Further components such as agent implementations, LLM integration,
knowledge augmentation, and scoring logic will be added incrementally.
