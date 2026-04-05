# Resume Annotation Reference Card
## Multi-Agent HR System — Bahria University Thesis

**Keep this open at all times while annotating.**  
When unsure where something goes, find it in the table below.

---

## Section Mapping — Where Does This Go?

| What you see in the resume | Section | Field |
|---|---|---|
| Name, full name | `basic_info` | `name` |
| Email address | `basic_info` | `email` |
| Phone / mobile / cell | `basic_info` | `phone` |
| City, country, address | `basic_info` | `location` |
| LinkedIn URL or linkedin.com/in/... | `basic_info` | `linkedin` |
| GitHub URL or github.com/... | `basic_info` | `github` |
| Personal website, portfolio, Behance, Kaggle, any other URL | `basic_info` | `portfolio[]` |
| | | |
| Bachelor's / BS / BSc / BE / BBA / BCS | `education` | `degrees[]` |
| Master's / MS / MBA / MPhil | `education` | `degrees[]` |
| PhD / Doctorate | `education` | `degrees[]` |
| Final Year Project / FYP / Thesis / Dissertation | `education` | `degrees[N].thesis_title` → attach to the degree it belongs to |
| Certifications / AWS Cert / ACCA / CFA / PMP / Google Cert | `education` | `certifications[]` |
| Courses / Training / Coursework / Short Courses / Udemy / Coursera | `education` | `courses[]` |
| Publications / Research Papers / Journal Articles / Conference Papers | `education` | `publications[]` |
| | | |
| Work Experience / Employment / Professional Experience / Job | `experience` | `jobs[]` with `type=full-time` |
| Part-time job | `experience` | `jobs[]` with `type=part-time` |
| Internship / Trainee / Apprentice | `experience` | `jobs[]` with `type=internship` |
| Volunteer Work / NGO / Community Service / Social Work | `experience` | `jobs[]` with `type=volunteer` |
| Freelance / Consulting / Self-employed / Contract work | `experience` | `jobs[]` with `type=freelance` |
| Projects / Academic Projects / Personal Projects / Side Projects | `experience` | `projects[]` |
| Research Experience (non-publication, lab work) | `experience` | `jobs[]` with `type=full-time` OR `projects[]` — use judgment |
| | | |
| Programming languages (Python, Java, C++, SQL, R) | `skills` | `technical[]` |
| ML / AI libraries (TensorFlow, PyTorch, Scikit-learn, Pandas) | `skills` | `technical[]` |
| Frameworks (Django, React, Spring Boot, Laravel) | `skills` | `technical[]` |
| Software tools, platforms, IDEs (Git, Docker, Jira, VS Code, AWS) | `skills` | `tools[]` |
| Microsoft Office / Excel / PowerPoint / Word | `skills` | `tools[]` |
| Accounting software (SAP, QuickBooks, Oracle) | `skills` | `tools[]` |
| Soft skills IF candidate explicitly lists them (Leadership, Communication) | `skills` | `soft[]` |
| Spoken / written human languages (English, Urdu, Arabic, French) | `skills` | `languages[]` |
| | | |
| Objective / Career Objective / Professional Objective | `self_evaluation` | `text` + `heading_found` |
| Summary / Professional Summary / Executive Summary | `self_evaluation` | `text` + `heading_found` |
| Profile / Professional Profile / Career Profile | `self_evaluation` | `text` + `heading_found` |
| About Me / About / Introduction | `self_evaluation` | `text` + `heading_found` |
| Personal Statement / Career Statement / Career Highlights | `self_evaluation` | `text` + `heading_found` |
| | | |
| References / Referees | **DISCARD** | Skip entirely |
| Hobbies / Interests / Extra-curricular | **DISCARD** | Skip entirely |
| Declaration ("I hereby declare...") | **DISCARD** | Skip entirely |
| Photograph / Signature | **DISCARD** | Not in text anyway |

---

## Skill Classification — Technical vs Tools

**Goes in `technical[]`** — things you *know*:
> Python, SQL, Java, C++, R, TensorFlow, PyTorch, Pandas, Numpy, Scikit-learn,
> Django, Flask, React, Node.js, Spring Boot, MERN, Machine Learning, Deep Learning,
> NLP, Computer Vision, Data Analysis, Statistics, IFRS, Financial Modelling

**Goes in `tools[]`** — things you *use*:
> Git, GitHub, Docker, Kubernetes, AWS, Azure, GCP, Jira, Trello, Slack,
> VS Code, PyCharm, Jupyter, Excel, PowerPoint, SAP, QuickBooks, Oracle,
> Tableau, Power BI, Postman, Linux, Windows Server

**When in doubt:** if it is a language or library → `technical`. If it is a platform, IDE, or software product → `tools`.

---

## Job Types — Which to Use

| Situation | type value |
|---|---|
| Regular paid employment (full time) | `full-time` |
| Part time paid employment | `part-time` |
| Internship, trainee, apprentice | `internship` |
| Volunteer, NGO, community, unpaid | `volunteer` |
| Freelance, self-employed, consulting | `freelance` |

---

## Anomalies — What to Flag

When annotating, note anything that is suspicious or inconsistent. These become ground truth for the agent's anomaly detection evaluation. Common examples:

| What you notice | Example flag text |
|---|---|
| Gap between jobs > 6 months | `"18-month gap: Jul 2021 – Jan 2023, no entry"` |
| Claims many years experience but graduated recently | `"Claims 10yr Python exp but graduated 2022"` |
| Skills listed do not match any experience bullets | `"Lists TensorFlow in skills but no ML work in experience"` |
| Dates are inconsistent (end before start) | `"Job end date 2019 is before start date 2021"` |
| No formal degree but applying for senior role | `"No degree listed — certifications only"` |

If you see nothing suspicious — leave anomalies blank. Not every resume has a flag.

---

## Completeness — How It Is Scored

The script computes this automatically. Just so you understand it:

| Field | Points |
|---|---|
| name present | 15 |
| email present | 15 |
| phone present | 10 |
| linkedin OR any portfolio link | 10 |
| at least 1 degree in education | 20 |
| at least 1 job OR 1 project | 20 |
| at least 1 technical skill | 10 |
| **Total** | **100** |

Self-evaluation, certifications, publications — bonus content. Not penalised for absence.

---

## Tips for Speed

- **The script prints the full PDF text at the top** — scroll up, read it, then answer questions going down. You should not need to open the PDF separately.
- **Pre-filled values in [brackets]** — just press Enter to accept. Only type when wrong.
- **Blank = null** — pressing Enter on an empty field means "not present in this resume".
- **Bullets** — you do not need to copy every bullet point. Note 2–3 key ones per job. The evaluation does not test bullet verbatim match.
- **Skills comma-separated** — type: `Python, SQL, TensorFlow` — the script splits them.
- **Ctrl+C to pause** — progress is saved after every resume. Resume the session any time with the same command.

---

## Contact

Any ambiguous cases — note them in the `annotator_notes` field the script provides at the end of each resume. The researcher reviews all notes before finalising ground truth.
