"""
Configuration management for HR Multi-Agent System.

This module provides centralized configuration for the entire application.
All settings are defined here and can be overridden via environment variables
loaded from the .env file.

Author: Hassam Kafeel
Project: MS Data Science Thesis - Multi-Agent HR Recruitment System
University: Bahria University
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
# This must be called before accessing any os.getenv()
load_dotenv()


class Config:
    """
    Centralized configuration class.

    Design Principles:
    - All paths are computed dynamically (portable across machines)
    - Settings can be overridden via .env file
    - Model is FIXED from .env (all agents use same model)
    - Temperature and max_tokens are flexible (set per agent)

    Usage:
        from src.utils.config import Config

        model = Config.OLLAMA_MODEL
        log_path = Config.LOGS_DIR / "app.log"
    """

    # ========== PROJECT PATHS ==========
    # Automatically determine project root directory
    # Works regardless of where the project is located
    BASE_DIR = Path(__file__).resolve().parent.parent.parent


    # ========== MAIN DIRECTORIES ==========
    SRC_DIR = BASE_DIR / "src"
    DATA_DIR = BASE_DIR / "data"
    LOGS_DIR = BASE_DIR / "logs"
    SCRIPTS_DIR = BASE_DIR / "scripts"
    TESTS_DIR = BASE_DIR / "tests"

    # ========== SRC SUBDIRECTORIES ==========
    AGENTS_DIR      = SRC_DIR / "agents"
    VECTOR_STORE_DIR = SRC_DIR / "vector_store"
    LLM_DIR         = SRC_DIR / "llm"
    PROMPTS_DIR     = SRC_DIR / "prompts"
    SCHEMAS_DIR     = SRC_DIR / "schemas"
    UTILS_DIR       = SRC_DIR / "utils"

    # ========== DATA SUBDIRECTORIES ==========
    VECTOR_DB_DIR         = DATA_DIR / "vector_db"
    UPLOADS_DIR           = DATA_DIR / "uploads"

    # ========== GROUND TRUTH (one dir per agent) ==========
    GT_DIR                     = DATA_DIR / "ground_truth"
    GROUND_TRUTH_DIR           = GT_DIR / "weight_assignment"   # legacy alias
    GT_WEIGHT_DIR              = GT_DIR / "weight_assignment"
    GT_SCORING_DIR             = GT_DIR / "scoring"
    GT_EXTRACTION_DIR          = GT_DIR / "resume_extraction"
    GT_BIAS_DIR                = GT_DIR / "bias"

    # ========== EVALUATIONS (results land in results/ subdir) ==========
    EVALUATIONS_DIR            = BASE_DIR / "evaluations"
    WEIGHT_EVAL_DIR            = EVALUATIONS_DIR / "weight_assignment" / "results"
    SCORING_EVAL_DIR           = EVALUATIONS_DIR / "scoring" / "results"
    EXTRACTION_EVAL_DIR        = EVALUATIONS_DIR / "resume_extraction" / "results"
    BIAS_EVAL_DIR              = EVALUATIONS_DIR / "bias" / "results"
    LEAVE_EVAL_DIR             = EVALUATIONS_DIR / "leave_management" / "results"
    FINANCE_EVAL_DIR           = EVALUATIONS_DIR / "finance" / "results"
    SYSTEM_EVAL_DIR            = EVALUATIONS_DIR / "system" / "results"

    # ========== VECTOR DB ==========
    WEIGHT_COLLECTION_NAME = "jd_few_shot_weights"
    RELEVANCE_THRESHOLD    = 1.1   # L2 distance — results above this are too dissimilar

    # ========== LLM CONFIGURATION (Groq) ==========
    # Model is FIXED — all agents use the same model for fair comparison.
    # Llama 3.3 70B via Groq cloud inference (reliable tool calling, free tier).
    # Embeddings remain fully local via sentence-transformers + ChromaDB.
    GROQ_MODEL    = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")

    # Delay between Groq API calls in bulk scripts (seconds).
    # 70B free tier: ~30 req/min. 4.0 s is safe for evaluation runs.
    # Reduce to 1.5 for interactive single-user production use.
    GROQ_REQUEST_DELAY = float(os.getenv("GROQ_REQUEST_DELAY", "4.0"))

    # Legacy Ollama settings — kept for reference, no longer used by agents.
    # Embeddings still run locally; these are not needed for inference.
    OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3:8b")      # unused
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")  # unused

    # ========== LOGGING CONFIGURATION ==========
    # File logging level: DEBUG (capture everything for analysis)
    FILE_LOG_LEVEL = os.getenv("LOG_LEVEL", "DEBUG")

    # Console logging level: INFO (clean output, no spam)
    CONSOLE_LOG_LEVEL = os.getenv("CONSOLE_LOG_LEVEL", "INFO")

    # Log file rotation settings
    LOG_FILE_MAX_SIZE = 10 * 1024 * 1024  # 10 MB per file
    LOG_BACKUP_COUNT = 5  # Keep 5 backup files (total ~50MB max)

    # Individual log file paths
    APP_LOG_FILE = LOGS_DIR / "app.log"
    AGENTS_LOG_FILE = LOGS_DIR / "agents.log"
    LLM_LOG_FILE = LOGS_DIR / "llm.log"
    DATABASE_LOG_FILE = LOGS_DIR / "database.log"
    ERRORS_LOG_FILE = LOGS_DIR / "errors.log"

    # ========== APPLICATION METADATA ==========
    PROJECT_NAME = "HR Multi-Agent Recruitment System"
    VERSION = "0.1.0"
    AUTHOR = "Hassam Kafeel"
    UNIVERSITY = "Bahria University"

    # ========== HELPER METHODS ==========
    @classmethod
    def ensure_directories(cls):
        """
        Create necessary directories if they don't exist.

        This method is called automatically when config.py is imported.
        Uses mkdir with parents=True and exist_ok=True to:
        - Create parent directories if needed
        - Not raise error if directory already exists

        Safe to call multiple times.
        """
        directories_to_create = [
            cls.DATA_DIR,
            cls.LOGS_DIR,
            cls.PROMPTS_DIR,
        ]

        for directory in directories_to_create:
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def validate_ollama_connection(cls):
        """
        Check if Ollama server is reachable.

        Returns:
            bool: True if Ollama is accessible, False otherwise

        Example:
            if Config.validate_ollama_connection():
                print("Ollama is ready!")
            else:
                print("Start Ollama: ollama serve")
        """
        try:
            import requests
            response = requests.get(
                f"{cls.OLLAMA_BASE_URL}/api/version",
                timeout=5
            )
            return response.status_code == 200
        except Exception:
            return False

    @classmethod
    def get_ollama_version(cls):
        """
        Get Ollama server version.

        Returns:
            str: Version string (e.g., "0.18.1") or "Unknown" if connection fails
        """
        try:
            import requests
            response = requests.get(
                f"{cls.OLLAMA_BASE_URL}/api/version",
                timeout=5
            )
            if response.status_code == 200:
                return response.json().get('version', 'Unknown')
        except Exception:
            pass
        return "Unknown"

    @classmethod
    def print_config(cls):
        """
        Print current configuration.

        Useful for debugging and verifying settings.
        """
        print("=" * 70)
        print(f"{cls.PROJECT_NAME}")
        print(f"Version {cls.VERSION} | {cls.AUTHOR} | {cls.UNIVERSITY}")
        print("=" * 70)
        print(f"\n📁 Paths:")
        print(f"   BASE_DIR: {cls.BASE_DIR}")
        print(f"   LOGS_DIR: {cls.LOGS_DIR}")
        print(f"   DATA_DIR: {cls.DATA_DIR}")
        print(f"   PROMPTS_DIR: {cls.PROMPTS_DIR}")
        print(f"\n🤖 LLM Settings:")
        print(f"   Model: {cls.OLLAMA_MODEL}")
        print(f"   Base URL: {cls.OLLAMA_BASE_URL}")
        print(f"\n📝 Logging:")
        print(f"   File level: {cls.FILE_LOG_LEVEL}")
        print(f"   Console level: {cls.CONSOLE_LOG_LEVEL}")
        print("=" * 70)


# ========== AUTO-INITIALIZATION ==========
# This runs automatically when config.py is imported
# Ensures directories exist before any code tries to use them
Config.ensure_directories()

# ========== OPTIONAL: DEBUG MODE ==========
# Uncomment to print config every time it's imported
# Useful during initial development
# if __name__ == "__main__":
#     Config.print_config()