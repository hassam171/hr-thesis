# Resume Extractor Agent — Architecture & Schema Design

**File:** `src/agents/resume_extractor_agent.py`
**Node:** `src/graph/nodes/resume_node.py`
**Thesis:** Multi-Agent HR Recruitment System — Bahria University
**Author:** Hassam Kafeel

---

## What It Does

The Resume Extractor Agent takes a resume in any format (PDF, DOCX, plain text) and
extracts structured data into 5 canonical sections. It is a **genuine tool-calling
agent** using the ReAct pattern — not a single structured-output call. The LLM
autonomously calls section-specific tools, reasons about ambiguous headings, detects
anomalies, normalises inconsistencies, and validates completeness before finalising.

**Supported entry points:**

| Trigger | Who | Behaviour |
|---|---|---|
| Chat: single resume | HR / DBA | Extract one file → return structured summary + store |
| Chat: batch (multiple files + JD) | HR / DBA | Extract all → store each → return count + preview |
| Batch script | Offline | Process all 361 dataset PDFs, skip already-extracted |

---

## The 5 Canonical Sections

These sections are **fixed** and align exactly with the Weight Assignment Agent's
section keys (`basic_info`, `education`, `experience`, `skills`, `self_evaluation`).
The downstream Resume Scoring Agent will multiply section scores against JD weights —
so the schema here must match those keys.

---

### Section 1 — `basic_info`

Contact and identity information.

| Field | Type | Notes |
|---|---|---|
| `name` | str | Full name as written |
| `email` | str | Primary email |
| `phone` | str | Primary phone number |
| `location` | str | City/country if present |
| `linkedin` | str | LinkedIn profile URL or handle |
| `github` | str | GitHub URL or handle |
| `portfolio` | list[str] | Any other URLs: personal site, Behance, Kaggle, etc. |

**What maps here from non-standard headings:**
- Any URL that is not LinkedIn/GitHub → `portfolio[]`
- Email embedded inside a LinkedIn URL → extract and move to `email`

---

### Section 2 — `education`

All academic credentials, training, and academic outputs.

| Field | Type | Notes |
|---|---|---|
| `degrees` | list[Degree] | See Degree schema below |
| `certifications` | list[Certification] | See below |
| `courses` | list[str] | Relevant coursework or short courses listed |
| `publications` | list[Publication] | Academic papers, journals, conference proceedings |

**Degree schema:**

| Field | Type | Notes |
|---|---|---|
| `degree` | str | e.g. "Bachelor of Science", "MS", "PhD" |
| `field` | str | e.g. "Computer Science", "Data Science" |
| `institution` | str | University/college name |
| `year` | str | Graduation year or "Expected YYYY" |
| `gpa` | str | GPA/CGPA if listed, else null |
| `thesis_title` | str | Final year project or thesis title if mentioned under this degree |

**Certification schema:**

| Field | Type | Notes |
|---|---|---|
| `name` | str | e.g. "AWS Solutions Architect" |
| `issuer` | str | e.g. "Amazon Web Services" |
| `year` | str | Year obtained if listed |

**Publication schema:**

| Field | Type | Notes |
|---|---|---|
| `title` | str | Full paper title |
| `venue` | str | Journal, conference, or platform name |
| `year` | str | Year published |

**What maps here from non-standard resume sections:**
- "Certifications" heading → `certifications[]`
- "Courses" / "Relevant Coursework" / "Training" → `courses[]`
- "Publications" / "Research Papers" / "Conference Papers" → `publications[]`
- "Final Year Project" / "Thesis" / "Dissertation" → `degrees[N].thesis_title`
  (attached to the degree it belongs to, not a top-level field)

---

### Section 3 — `experience`

All professional and project work, regardless of whether it was paid.

| Field | Type | Notes |
|---|---|---|
| `jobs` | list[Job] | See Job schema below |
| `projects` | list[Project] | See Project schema below |

**Job schema:**

| Field | Type | Notes |
|---|---|---|
| `title` | str | Job title / role |
| `company` | str | Organisation name |
| `start` | str | Start date (YYYY-MM or YYYY) |
| `end` | str | End date or "Present" |
| `type` | str | `"full-time"` / `"part-time"` / `"internship"` / `"volunteer"` / `"freelance"` |
| `bullets` | list[str] | Responsibility/achievement lines verbatim |

**Project schema:**

| Field | Type | Notes |
|---|---|---|
| `name` | str | Project name or title |
| `tech_stack` | list[str] | Technologies/tools used (if listed) |
| `description` | str | Brief description |
| `duration` | str | Duration if mentioned |
| `context` | str | `"academic"` / `"personal"` / `"professional"` if determinable |

**What maps here from non-standard resume sections:**
- "Work Experience" / "Employment" / "Professional Experience" → `jobs[]`
- "Internship" heading → `jobs[]` with `type="internship"`
- "Volunteer Work" / "Community Service" / "NGO Experience" → `jobs[]` with `type="volunteer"`
- "Freelance" / "Consulting" → `jobs[]` with `type="freelance"`
- "Projects" / "Academic Projects" / "Personal Projects" / "Side Projects" → `projects[]`
- "Research Experience" (non-publication) → `jobs[]` with `type="full-time"` or project entry

**What is discarded:**
- "References" / "Referees" section → **discarded entirely** (other people's contact info)
- "Interests" / "Hobbies" / "Extra-Curricular" → **discarded** (not relevant for scoring)
- "Awards" / "Honors" → see note below*

> *Awards: If award is academic (Dean's List, Gold Medal) → attach to relevant
> `degrees[N]` entry as a note in the bullets or thesis field. If professional
> (Employee of the Month) → attach to relevant `jobs[N].bullets[]`. Awards are
> not a standalone field — they are context attached to where they were earned.

---

### Section 4 — `skills`

All competencies, normalised and deduplicated.

| Field | Type | Notes |
|---|---|---|
| `technical` | list[str] | Programming languages, frameworks, ML libraries |
| `tools` | list[str] | Software, platforms, DevOps tools |
| `soft` | list[str] | Leadership, communication, etc. — only if candidate explicitly lists them |
| `languages` | list[str] | Spoken/written human languages (English, Urdu, Arabic) |

**Normalisation rules applied by the agent:**
- "Python" / "Python3" / "python programming" → `"Python"` (one entry)
- "MS Office" / "Microsoft Office" / "MS-Office" → `"Microsoft Office"`
- "DBMS" / "Database Management" / "SQL Databases" → keep as-is unless a specific DB is named

**Implicit skill inference** (agent reasons from experience bullets):
- Mentions "sprint planning", "daily standups", "Jira boards" → infers `"Agile/Scrum"` — added to `tools[]` with `inferred: true` flag
- Mentions "led a team of 5" → infers `"Team Leadership"` — added to `soft[]` with `inferred: true`

**What maps here from non-standard sections:**
- "Technical Skills" / "Core Competencies" / "Technologies" → `technical[]` or `tools[]`
- "Languages" heading with spoken languages → `languages[]`
- "Languages" heading with programming languages → `technical[]`

---

### Section 5 — `self_evaluation`

The candidate's own summary of themselves — verbatim, no paraphrasing.

| Field | Type | Notes |
|---|---|---|
| `text` | str | The objective/summary paragraph as written |
| `heading_found` | str | The actual heading used: "Objective", "Summary", "Profile", "About Me", "Career Statement", etc. |

**What maps here from non-standard headings:**
- "Objective" / "Career Objective" / "Professional Objective" → `self_evaluation`
- "Summary" / "Professional Summary" / "Executive Summary" → `self_evaluation`
- "Profile" / "Professional Profile" → `self_evaluation`
- "About Me" / "About" → `self_evaluation`
- "Personal Statement" / "Career Statement" → `self_evaluation`
- "Introduction" (if it reads like a personal summary) → `self_evaluation`

If none of these are found: `self_evaluation.text = null`, `heading_found = null`.

---

## Agentic Reasoning Behaviours

Beyond extraction, the agent actively reasons and flags issues. These appear in the
response to HR and are stored alongside the extracted JSON.

### 1. Employment Gap Detection
The agent calculates gaps between consecutive `jobs[]` entries. Any gap > 6 months
with no explanation is flagged:
> "18-month gap detected: July 2021 – January 2023. No entry covers this period.
>  Flagging for HR review."

### 2. Anomaly Flagging
Cross-references claims against facts:
> "Candidate claims 10 years of Python experience (since 2014) but graduation year
>  is 2022. Possible exaggeration — flagged."

### 3. Skill Normalisation
Deduplicates and standardises skill names across the whole resume:
> "Found 'Python', 'Python3', 'python programming' — merged to single 'Python' entry."
> "Found 'MS Office', 'Microsoft Office' — standardised to 'Microsoft Office'."

### 4. Duplicate Candidate Detection
Before storing, queries `candidates` DB table by email and LinkedIn:
> "Candidate already on record (extracted 2025-11-01, Finance role). Updating
>  their record with new extraction."

### 5. Completeness Scoring
Reports what is present and what is missing:
> "Completeness: 72%. Present: name, email, phone, 2 degrees, 3 jobs, 14 skills.
>  Missing: LinkedIn, GitHub, self_evaluation section."

### 6. Section Heading Inference
The agent does not pattern-match on fixed heading names. It reads the heading and
reasons:
> "Found heading 'Career Highlights' — not a standard section name. Reading content:
>  it describes a career objective. Mapping to self_evaluation."

### 7. JD Alignment Preview *(when JD provided alongside resume)*
When HR submits both a JD and a resume together:
> "JD requires: Python, SQL, TensorFlow, AWS, 3+ years experience.
>  Candidate has: Python ✓, SQL ✓, TensorFlow ✓, AWS ✗, 4 years experience ✓.
>  Skill overlap: 4/5 (80%). Missing: AWS."

### 8. Implicit Skill Inference
The agent scans experience bullets for skills not explicitly listed:
> "Candidate never listed 'Agile' in skills section but mentions 'sprint planning'
>  and 'Jira' in job bullets. Adding to tools[] with inferred=true."

---

## Tool Definitions (7 tools)

| Tool | Input | Output | Purpose |
|---|---|---|---|
| `parse_document` | `file_path: str` | Raw text string | PDF/DOCX/TXT → plain text |
| `extract_basic_info` | `resume_text: str` | BasicInfo JSON | Name, contacts, links |
| `extract_education` | `resume_text: str` | Education JSON | Degrees, certs, courses, pubs |
| `extract_experience` | `resume_text: str` | Experience JSON | Jobs + projects |
| `extract_skills` | `resume_text: str` | Skills JSON | Technical, tools, soft, languages |
| `extract_self_evaluation` | `resume_text: str` | SelfEval JSON | Objective/summary, heading found |
| `validate_extraction` | `all_sections: str` | Validation report | Completeness, anomalies, gaps, flags |

**Tool-calling loop** (max 10 iterations):
```
parse_document(file_path)
    → extract_basic_info(text)
    → extract_education(text)
    → extract_experience(text)
    → extract_skills(text)
    → extract_self_evaluation(text)
    → validate_extraction(combined_sections_json)
    → [LLM reasons about validation output, may re-call a section tool if gaps found]
    → [final natural language response + structured ResumeData stored]
```

---

## Confidence Scoring

| Signal | Weight | Description |
|---|---|---|
| **S1** Section completeness | 0.35 | How many of the 5 sections have non-null content |
| **S2** basic_info richness | 0.25 | email + phone present = 0.5; + linkedin/github = 1.0 |
| **S3** Validation clean | 0.25 | No anomalies or critical gaps flagged by validate tool |
| **S4** Self-evaluation found | 0.15 | self_evaluation.text is non-null |

---

## Storage

**JSON file:** `data/extracted_resumes/<domain>/<role>/<candidate_name>.json`
Mirrors the source folder structure.

**DB table:** `candidates`
```sql
id, full_name, email, phone, linkedin, github,
source_file, domain, role_applied,
extracted_json_path, completeness_score,
flags (JSON array of anomaly/gap strings),
extraction_timestamp, extracted_by (user_id)
```

**Index file:** `data/extracted_resumes/index.json`
Flat list of all extractions — path, name, domain, role, timestamp, completeness.
Used by the future Scoring Agent to query candidates without scanning the file system.

---

## What Is Discarded

| Section | Reason |
|---|---|
| References / Referees | Other people's contact info — irrelevant for scoring |
| Interests / Hobbies | Not a scoreable competency |
| Extra-curricular activities | Subsumed into experience if substantive; otherwise discarded |
| Declaration | Standard boilerplate — no information value |
| Photo / Signature | Not extractable from text layer; irrelevant for text-based scoring |

---

## Evaluation Design (future)

- **Accuracy**: Extract 20 resumes manually, compare against agent output per field
- **Heading robustness**: Feed 10 resumes with non-standard headings, check section mapping accuracy
- **Anomaly detection**: Plant known anomalies in 5 resumes (gaps, date contradictions), check detection rate
- **Completeness scoring calibration**: Compare agent completeness score against manual assessment

---

## Downstream Pipeline

```
Resume Extractor Agent  →  candidates DB + extracted JSON
        ↓
Resume Scoring Agent    →  score each section against JD weights (auto-chains BiasAgent on batch)
        ↓
Bias Detection Agent    →  flag demographic signals in scoring
        ↓
Explain Agent           →  XAI — 1-2 sentence explanation per candidate score
```
