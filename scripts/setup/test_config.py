"""
Configuration and setup validation script.

This script tests that your development environment is properly configured
before you start building agents. It checks:
- Directory structure
- Ollama connection
- Model availability
- Configuration settings
- Package dependencies

Run this after initial setup and whenever configuration changes.

Usage:
    python scripts/test_config.py

Author: Hassam Kafeel
"""

import sys
from pathlib import Path

# Add project root to path so we can import
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from src.utils.config import Config
import subprocess
import os


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print('=' * 70)


def test_imports():
    """Test that all required packages are installed."""
    print_section("Testing Package Dependencies")

    required_packages = {
        'dotenv': 'python-dotenv',
        'ollama': 'ollama',
        'requests': 'requests',
        'pydantic': 'pydantic',
    }

    missing_packages = []

    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"   ✅ {package_name:20s} - installed")
        except ImportError:
            print(f"   ❌ {package_name:20s} - MISSING")
            missing_packages.append(package_name)

    if missing_packages:
        print(f"\n❌ Missing packages. Install with:")
        print(f"   pip install {' '.join(missing_packages)}")
        return False

    print("\n✅ All required packages installed")
    return True


def test_paths():
    """Test that all required directories exist and are accessible."""
    print_section("Testing Directory Structure")

    paths_to_check = {
        "BASE_DIR": Config.BASE_DIR,
        "SRC_DIR": Config.SRC_DIR,
        "DATA_DIR": Config.DATA_DIR,
        "LOGS_DIR": Config.LOGS_DIR,
        "PROMPTS_DIR": Config.PROMPTS_DIR,
        "SCHEMAS_DIR": Config.SCHEMAS_DIR,
        "AGENTS_DIR": Config.AGENTS_DIR,
    }

    all_exist = True

    for name, path in paths_to_check.items():
        exists = path.exists()
        status = "✅" if exists else "❌"
        print(f"   {status} {name:15s} : {path}")

        if not exists:
            all_exist = False

    if all_exist:
        print("\n✅ All directories exist")
    else:
        print("\n⚠️  Some directories missing (this is OK - they'll be created)")

    # Test if we can write to logs directory
    try:
        test_file = Config.LOGS_DIR / ".test_write"
        test_file.touch()
        test_file.unlink()
        print("✅ Can write to logs directory")
        return True
    except Exception as e:
        print(f"❌ Cannot write to logs directory: {e}")
        return False


def test_ollama_connection():
    """Test connection to Ollama server."""
    print_section("Testing Ollama Connection")

    print(f"   Target URL: {Config.OLLAMA_BASE_URL}")
    print(f"   Model: {Config.OLLAMA_MODEL}")
    print()

    # Test 1: Check if Ollama is running
    print("   Testing connection...")
    if Config.validate_ollama_connection():
        version = Config.get_ollama_version()
        print(f"   ✅ Ollama is running (version {version})")
    else:
        print(f"   ❌ Cannot connect to Ollama at {Config.OLLAMA_BASE_URL}")
        print()
        print("   Fix:")
        print("   1. Open a new terminal")
        print("   2. Run: ollama serve")
        print("   3. Keep that terminal open")
        print("   4. Rerun this test")
        return False

    # Test 2: Check if ollama CLI is available
    print("\n   Testing Ollama CLI...")
    try:
        result = subprocess.run(
            ['ollama', '--version'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            version_line = result.stdout.strip().split('\n')[0]
            print(f"   ✅ Ollama CLI available: {version_line}")
        else:
            print(f"   ❌ Ollama CLI error: {result.stderr}")
            return False
    except FileNotFoundError:
        print("   ❌ Ollama CLI not found in PATH")
        print("      Install from: https://ollama.ai/download")
        return False
    except Exception as e:
        print(f"   ❌ Error checking Ollama CLI: {e}")
        return False

    # Test 3: Check if configured model is available
    print(f"\n   Checking if model '{Config.OLLAMA_MODEL}' is available...")
    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode == 0:
            available_models = result.stdout

            # Check if our model is in the list
            if Config.OLLAMA_MODEL in available_models:
                print(f"   ✅ Model '{Config.OLLAMA_MODEL}' is available")
            else:
                print(f"   ❌ Model '{Config.OLLAMA_MODEL}' NOT found")
                print()
                print("   Available models:")
                for line in available_models.strip().split('\n')[1:]:  # Skip header
                    if line.strip():
                        model_name = line.split()[0]
                        print(f"      - {model_name}")
                print()
                print(f"   To download the model:")
                print(f"   ollama pull {Config.OLLAMA_MODEL}")
                return False
        else:
            print(f"   ❌ Could not list models: {result.stderr}")
            return False

    except Exception as e:
        print(f"   ❌ Error checking models: {e}")
        return False

    # Test 4: Try a simple LLM call
    print("\n   Testing actual LLM call...")
    try:
        from src.llm.ollama_client import OllamaClient

        llm = OllamaClient(temperature=0.0, max_tokens=20)
        messages = [
            {"role": "system", "content": "Reply with just 'OK'"},
            {"role": "user", "content": "Test"}
        ]

        response = llm.chat(messages)

        if response and response != "LLM_ERROR":
            print(f"   ✅ LLM responded: '{response.strip()[:50]}...'")
            print("\n✅ Ollama is fully functional")
            return True
        else:
            print("   ❌ LLM returned error")
            return False

    except Exception as e:
        print(f"   ❌ LLM call failed: {e}")
        return False


def test_configuration():
    """Test that configuration settings are valid."""
    print_section("Testing Configuration Settings")

    print(f"   Project: {Config.PROJECT_NAME}")
    print(f"   Version: {Config.VERSION}")
    print(f"   Author: {Config.AUTHOR}")
    print()

    # Check .env file exists
    env_file = Config.BASE_DIR / ".env"
    if env_file.exists():
        print(f"   ✅ .env file found")
    else:
        print(f"   ⚠️  .env file not found (using defaults)")

    # Check LOG_LEVEL is valid
    valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
    if Config.FILE_LOG_LEVEL in valid_log_levels:
        print(f"   ✅ File log level: {Config.FILE_LOG_LEVEL}")
    else:
        print(f"   ❌ Invalid file log level: {Config.FILE_LOG_LEVEL}")
        return False

    if Config.CONSOLE_LOG_LEVEL in valid_log_levels:
        print(f"   ✅ Console log level: {Config.CONSOLE_LOG_LEVEL}")
    else:
        print(f"   ❌ Invalid console log level: {Config.CONSOLE_LOG_LEVEL}")
        return False

    print("\n✅ Configuration is valid")
    return True


def test_logger():
    """Test that logging system works."""
    print_section("Testing Logging System")

    try:
        from src.utils.logger import get_logger

        # Create test logger
        logger = get_logger("test_config")

        # Test different log levels
        logger.debug("Test DEBUG message")
        logger.info("Test INFO message")
        logger.warning("Test WARNING message")

        print("   ✅ Logger created successfully")
        print(f"   ✅ Logs written to: {Config.LOGS_DIR}")

        # Check if log file was created
        log_files = list(Config.LOGS_DIR.glob("*.log"))
        if log_files:
            print(f"   ✅ Found {len(log_files)} log file(s)")
        else:
            print("   ⚠️  No log files created yet")

        return True

    except Exception as e:
        print(f"   ❌ Logger test failed: {e}")
        return False


def main():
    """Run all tests and report results."""
    print("\n" + "=" * 70)
    print("  HR MULTI-AGENT SYSTEM - CONFIGURATION VALIDATION")
    print("=" * 70)
    print(f"\nProject Root: {Config.BASE_DIR}")

    # Run all tests
    results = {
        "Package Dependencies": test_imports(),
        "Directory Structure": test_paths(),
        "Configuration Settings": test_configuration(),
        "Logging System": test_logger(),
        "Ollama Connection": test_ollama_connection(),
    }

    # Summary
    print_section("Test Summary")

    all_passed = True
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {status:10s} {test_name}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 70)

    if all_passed:
        print("✅ ALL TESTS PASSED - Ready to build agents!")
        print("=" * 70)
        return 0
    else:
        print("❌ SOME TESTS FAILED - Fix issues above before proceeding")
        print("=" * 70)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)