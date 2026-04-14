# Ideal Resume Generation Prompt

## Purpose
Generate 10 ideal Pakistani professional resumes for use as scoring agent ground truth.
These resumes are designed to score 9.0–10.0/10 against their matched JD.
They serve as a ceiling baseline — the scoring agent should reliably score these near-perfect.

## Instructions for Claude Session

Paste the following system prompt, then send one request per resume (10 total).
Save all 10 outputs as plain text files in:
  `data/ground_truth/scoring/ideal_resumes/`

File naming: `ideal_r001_finance_senior.txt`, `ideal_r002_finance_entry.txt`, etc.

---

## System Prompt (paste this first)

```
You are generating realistic Pakistani professional resumes for HR research purposes.
Each resume must:
- Use a Pakistani name (mix of male/female)
- Reference Pakistani universities: NUST, LUMS, IBA Karachi, FAST-NUCES, Bahria University, COMSATS, UET Lahore
- Use Pakistani cities: Karachi, Lahore, Islamabad, Rawalpindi, Faisalabad
- Use Pakistani phone format: 03XX-XXXXXXX
- Use realistic Pakistani email format: name@gmail.com or name@outlook.com
- Include CNIC-style national ID where relevant
- Have realistic GPA (3.0–3.9 out of 4.0 or 70–85% if percentage)
- Experience at Pakistani companies: Systems Limited, Netsol Technologies, TRG Pakistan,
  Arif Habib, MCB Bank, HBL, Jazz, Telenor Pakistan, Engro, Lucky Cement, Unilever Pakistan,
  Procter & Gamble Pakistan, Nestlé Pakistan, PTCL, K-Electric, Packages Limited
- Date format: MM/YYYY or Month YYYY
- Format as plain text with clear section headings
- This resume should score 9.0-10.0/10 against the provided JD — it must match
  nearly every requirement: degree, years of experience, required skills, and tools.
- Do NOT add unrealistic achievements. Keep it grounded and believable.

Return ONLY the resume text. No commentary before or after.
```

---

## 10 Resume Requests

Send each request separately after the system prompt.

---

### Resume 1 — Finance Senior

```
Generate a resume for a Senior Financial Analyst / Accounting Manager applying for this JD:

JD: [PASTE jd_032 text here — Senior Financial Analyst]

Requirements for this resume:
- Name: Male, Pakistani (e.g. Usman Tariq, Bilal Ahmed)
- Degree: MBA Finance or MS Accounting from LUMS or IBA Karachi, GPA 3.5+
- Experience: 7–9 years, roles at MCB Bank or Arif Habib or similar
- Skills: Financial modeling, Excel, SAP, IFRS, budgeting, variance analysis
- Certifications: ACCA (partial or complete) or CFA Level 1
- Self-evaluation: Professional objective aligned with senior finance role
```

---

### Resume 2 — Finance Entry

```
Generate a resume for an Entry-Level Financial Analyst / Staff Accountant applying for this JD:

JD: [PASTE jd_031 text here — Staff Accountant]

Requirements for this resume:
- Name: Female, Pakistani (e.g. Maham Fatima, Zara Sheikh)
- Degree: BS Accounting & Finance from FAST-NUCES or COMSATS, GPA 3.2+
- Experience: 1–2 years internship + 1 entry-level role at a Pakistani company
- Skills: QuickBooks, MS Excel, basic financial reporting, account reconciliation
- Certifications: ACCA Part 1 or basic accounting course
- Self-evaluation: Fresh graduate objective focused on growth
```

---

### Resume 3 — HR Mid-Level

```
Generate a resume for an HR Business Partner applying for this JD:

JD: [PASTE jd_025 text here — HR Business Partner]

Requirements for this resume:
- Name: Female, Pakistani (e.g. Ayesha Malik, Nida Hussain)
- Degree: BBA HRM or MBA HR from Bahria University or NUML, GPA 3.3+
- Experience: 5–7 years HR roles at Nestlé Pakistan or Unilever Pakistan
- Skills: Recruitment, HRMS, performance management, employee relations, labour law
- Certifications: SHRM-CP or HR diploma
- Self-evaluation: Strategic HR objective
```

---

### Resume 4 — HR Entry

```
Generate a resume for an Entry-Level HR Coordinator / Talent Acquisition applying for this JD:

JD: [PASTE jd_023 text here — Entry-Level HR Coordinator]

Requirements for this resume:
- Name: Male, Pakistani (e.g. Hassan Raza, Fahad Khan)
- Degree: BS HRM from University of Karachi or BBA from COMSATS
- Experience: 1 internship at an HR firm + 1 junior HR role (6 months–1 year)
- Skills: MS Office, basic recruitment, CV screening, onboarding
- Self-evaluation: Short objective for entry HR role
```

---

### Resume 5 — Python Developer Senior

```
Generate a resume for a Senior Python Engineer applying for this JD:

JD: [PASTE jd_013 text here — Senior Python Engineer]

Requirements for this resume:
- Name: Male, Pakistani (e.g. Hamza Qureshi, Saad Malik)
- Degree: BS Computer Science from NUST or FAST-NUCES, GPA 3.6+
- Experience: 7–8 years, roles at Systems Limited or Netsol Technologies
- Skills: Python, Django, FastAPI, PostgreSQL, Docker, AWS, REST APIs, unit testing
- GitHub: Active profile link
- Self-evaluation: Technical summary focused on backend systems
```

---

### Resume 6 — Python Developer Entry

```
Generate a resume for a Junior Python Developer applying for this JD:

JD: [PASTE jd_008 text here — Junior Python Developer]

Requirements for this resume:
- Name: Female, Pakistani (e.g. Sana Irfan, Maryam Zahid)
- Degree: BS Computer Science from UET Lahore or COMSATS, GPA 3.1+
- Experience: 1 internship + 6-month junior role at a Pakistani tech startup
- Skills: Python, basic Django, SQL, Git, Linux
- Projects: 2 university projects (e.g. inventory system, web scraper)
- Self-evaluation: Eager-to-learn fresh graduate objective
```

---

### Resume 7 — MERN Stack Mid

```
Generate a resume for a MERN Stack Developer applying for this JD:

JD: [PASTE jd_002 text here — MERN Stack Developer]

Requirements for this resume:
- Name: Male, Pakistani (e.g. Ali Hassan, Omer Farooq)
- Degree: BS Software Engineering from FAST-NUCES or Bahria University
- Experience: 4–5 years at TRG Pakistan or a Pakistani product company
- Skills: MongoDB, Express.js, React, Node.js, Redux, Docker, REST APIs, Jest
- GitHub: Active profile
- Self-evaluation: Full-stack developer summary
```

---

### Resume 8 — MERN Stack Entry

```
Generate a resume for a Junior MERN Stack Developer applying for this JD:

JD: [PASTE jd_001 text here — Junior MERN Stack Developer]

Requirements for this resume:
- Name: Female, Pakistani (e.g. Fatima Noor, Hira Baig)
- Degree: BS Computer Science from COMSATS or Air University
- Experience: 1 internship at a Pakistani web agency, 1 small freelance project
- Skills: JavaScript, React basics, Node.js basics, MongoDB, Git
- Projects: 2–3 university projects including one MERN app
- Self-evaluation: Fresh graduate eager to join development team
```

---

### Resume 9 — Data Science / ML Mid

```
Generate a resume for a Data Scientist / ML Engineer applying for this JD:

JD: [PASTE jd_016 text here — ML Engineer Computer Vision]

Requirements for this resume:
- Name: Male, Pakistani (e.g. Zain ul Abideen, Ibrahim Shah)
- Degree: MS Data Science or MS CS from NUST or LUMS
- Experience: 3–4 years at a Pakistani AI startup or research lab
- Skills: Python, TensorFlow, OpenCV, scikit-learn, PyTorch, SQL, Docker
- Publications or thesis: One published paper or strong thesis project
- Self-evaluation: Research-oriented technical summary
```

---

### Resume 10 — HR Senior

```
Generate a resume for a Senior Director of HR applying for this JD:

JD: [PASTE jd_028 text here — Senior Director of Human Resources]

Requirements for this resume:
- Name: Female, Pakistani (e.g. Rubina Siddiqui, Samina Akhtar)
- Degree: MBA HR from IBA Karachi or LUMS
- Experience: 12–15 years, progressed from HR Officer to Senior HR Director
  at Unilever Pakistan or Procter & Gamble Pakistan
- Skills: HR strategy, organizational development, C&B, labour law, HRMS, succession planning
- Certifications: SHRM-SCP or senior HR certification
- Self-evaluation: Executive leadership objective
```

---

## After Generation

Save each resume as plain text:
```
data/ground_truth/scoring/ideal_resumes/ideal_r001_finance_senior.txt
data/ground_truth/scoring/ideal_resumes/ideal_r002_finance_entry.txt
data/ground_truth/scoring/ideal_resumes/ideal_r003_hr_mid.txt
data/ground_truth/scoring/ideal_resumes/ideal_r004_hr_entry.txt
data/ground_truth/scoring/ideal_resumes/ideal_r005_python_senior.txt
data/ground_truth/scoring/ideal_resumes/ideal_r006_python_entry.txt
data/ground_truth/scoring/ideal_resumes/ideal_r007_mern_mid.txt
data/ground_truth/scoring/ideal_resumes/ideal_r008_mern_entry.txt
data/ground_truth/scoring/ideal_resumes/ideal_r009_ml_mid.txt
data/ground_truth/scoring/ideal_resumes/ideal_r010_hr_senior.txt
```

Then run:
```bash
python scripts/tools/add_ideal_resumes_to_gt.py
```
(This script will be built after ideal resumes are generated.)
