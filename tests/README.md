# Tests

Unit and integration tests for the multi-agent HR system.

## Running Tests

```bash
# From project root with venv active
pytest tests/ -v
```

## Test Files

| File | What it tests |
|---|---|
| `test_embeddings.py` | ChromaDB vector store — insert, query, similarity search |
| `test_resume_schema.py` | Pydantic resume schema validation |
| `test_weight_schema.py` | Pydantic weight assignment schema validation |

## Notes

- Tests assume the virtual environment is active and Ollama is running for any LLM-dependent tests.
- Database tests use an in-memory SQLite instance to avoid touching `data/hr_system.db`.
- Run `scripts/create_embeddings.py` before running embedding tests.
