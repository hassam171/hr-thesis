# Job Description Dataset Generation Documentation

## Metadata
- **Created By**: Hassam Kafeel
- **Date**: March 28, 2025
- **Thesis**: Multi-Agent HR Recruitment System
- **Supervisor**: Dr. Sumaira Kausar
- **University**: Bahria University Islamabad
- **Purpose**: Generate realistic job descriptions for Weight-Assign-Agent evaluation

---

## Dataset Specifications

### Total Job Descriptions: 35

### Domain Distribution (5 domains):
1. MERN Stack / Full-Stack Development: 7 JDs
2. Python Development: 7 JDs
3. Computer Vision / Machine Learning: 8 JDs
4. HR / Recruitment: 7 JDs
5. Finance / Accounting: 6 JDs

### Seniority Distribution:
- Entry-level (0-2 years): 8 JDs
- Mid-level (3-5 years): 14 JDs
- Senior-level (5+ years): 13 JDs

### Length Distribution:
- Short (100-200 words): 7 JDs
- Medium (200-350 words): 21 JDs
- Long (350-600 words): 7 JDs

### Special Cases:
- Remote work mentioned: 5-7 JDs
- PhD preferred/required: 2-3 JDs
- Leadership responsibilities: 4-5 JDs

---

## JSON Output Structure
```json
{
  "jd_id": "jd_001",
  "domain": "mern_stack|python|computer_vision|hr|finance",
  "seniority": "entry|mid|senior",
  "role_title": "Job Title",
  "jd_text": "Complete job description text (100-600 words)",
  "word_count": 287,
  "character_count": 1843,
  "weights": null,
  "reasoning": null,
  "metadata": {
    "role_type": "technical|semi_technical|non_technical",
    "remote": "true|false",
    "years_required": "5+|3-5|0-2"
  }
}
```

---

## Key Requirements

### JD Text Must Include:
- **Seniority signals**: Years of experience, level indicators
- **Technical skills**: Specific technologies, frameworks, tools
- **Education requirements**: Degree requirements or lack thereof
- **Responsibilities**: What the role involves
- **Remote status**: If applicable

### Writing Style:
- Vary between formal, casual, bullet-heavy, prose-heavy
- Mix different JD structures and sections

### Output Format:
- JSONL (JSON Lines): One JSON object per line
- No array brackets, no commas between lines

---

## Generation Details

**LLM Used**: Claude (Anthropic)
**Temperature**: Default
**Date Generated**: [Fill in after generation]
**Time Taken**: [Fill in after generation]

---

## Post-Generation Validation

After generation, verified:
- [ ] All 35 JDs generated
- [ ] Domain distribution correct
- [ ] Seniority distribution correct
- [ ] Length distribution correct
- [ ] Clear signals in all jd_text fields
- [ ] Valid JSONL format
- [ ] Accurate word/character counts

---

## Dataset Split

**Few-Shot Examples (15 JDs):**
- Used for training the agent (in vector database)
- Files: jd_001 through jd_015
- Saved to: `weight_examples.jsonl`

**Test Set (20 JDs):**
- Used for evaluation only
- Files: jd_016 through jd_035
- Saved to: `test_set.jsonl`

---

## Ground Truth Assignment

**Phase 1**: Author scoring (Hassam Kafeel)
- Date: [To be filled]
- Method: Manual assignment using thesis rubric
- File: `data/ground_truth/hassam_scores.jsonl`

**Phase 2**: Expert validation
- Expert 1: [HR Manager name]
- Date: [To be filled]
- File: `data/ground_truth/expert1_scores.jsonl`

**Phase 3**: Final ground truth
- Method: Consensus/averaging of expert scores
- File: `data/ground_truth/final_ground_truth.jsonl`

---

## Notes

This dataset was generated to evaluate the Dynamic-Weight-Assign-Agent component of the multi-agent recruitment system. The agent uses these JDs to learn weight assignment patterns through few-shot learning and RAG (Retrieval-Augmented Generation).

All weights are assigned by human experts, not by LLM, to avoid circular reasoning in evaluation.
```

---
