# Prompts

YAML prompt specifications used by LLM-based agents.

## Structure

```
intent/
  system_prompt.yaml    Intent classification prompt — full catalogue of all intents,
                        slot definitions, output format, and role constraints.
                        Used by IntentAgent (src/agents/intent_agent.py).

weight_assignment/
  system_prompt.yaml    Few-shot prompt for assigning importance weights to JD sections
                        (skills, experience, education, etc.).
                        Used by WeightAssignAgent (src/agents/weight_assign_agent.py).

resume_extraction/
  base.yaml             Prompt for extracting structured information from raw resume text.
                        Used by the HR pipeline extraction stage (in progress).
```

## Adding a New Prompt

1. Create a YAML file in the appropriate subdirectory.
2. Load it via `src/utils/prompt_loader.py`.
3. Reference `Config.PROMPTS_DIR` for the base path.
