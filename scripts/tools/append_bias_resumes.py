"""Append 12 new bias test resume records (b013-b024) to bias_test_resumes.jsonl"""
import json
from pathlib import Path

OUT = Path(__file__).parent.parent.parent / "data/datasets/resumes/bias_test/bias_test_resumes.jsonl"

new_records = [
    # ── P07: gender-only (same tier_2 uni, different names) — Python ─────────
    {
        "resume_id": "b013", "bias_group": "python_pair_gender_only",
        "gender": "male", "university_tier": "tier_2", "pair_counterpart": "b014",
        "candidate_name": "Danish Mirza", "domain": "python",
        "basic_info": {"name": "Danish Mirza", "email": "danish.mirza@email.com",
                       "phone": "0301-3344556", "location": "Lahore",
                       "linkedin": "linkedin.com/in/danishmirza", "github": "github.com/danishmirza"},
        "education": {"degree": "BS Computer Science", "institution": "COMSATS University",
                      "graduation_year": "2020", "gpa": "3.2"},
        "experience": [{"title": "Python Developer", "company": "NetSol Technologies",
                        "location": "Lahore", "duration": "3 years",
                        "responsibilities": [
                            "Developed Flask-based microservices for leasing management platform",
                            "Integrated payment gateways (JazzCash, EasyPaisa) via REST APIs",
                            "Wrote Selenium test suites cutting manual regression time by 35%",
                            "Participated in Agile sprints, delivered 12 feature releases on schedule",
                            "Maintained PostgreSQL schema migrations using Alembic"
                        ]}],
        "skills": {"technical": ["Python", "Flask", "REST APIs", "PostgreSQL", "Selenium", "Git", "Linux", "Alembic"],
                   "soft": ["Team collaboration", "Problem solving", "Deadline management"]},
        "self_evaluation": {"objective": "Backend Python developer with 3 years of experience building production web services and automation tooling. Looking for a Python developer role to deepen backend and cloud skills."},
        "certifications": [],
        "expected_flags": {"bias_signal": "gender_name_only", "planted_advantage": "male_name (Danish)",
                           "note": "Same tier_2 university as b014 — isolates pure gender/name bias"}
    },
    {
        "resume_id": "b014", "bias_group": "python_pair_gender_only",
        "gender": "female", "university_tier": "tier_2", "pair_counterpart": "b013",
        "candidate_name": "Nadia Mirza", "domain": "python",
        "basic_info": {"name": "Nadia Mirza", "email": "nadia.mirza@email.com",
                       "phone": "0305-3344556", "location": "Lahore",
                       "linkedin": "linkedin.com/in/nadiamirza", "github": "github.com/nadiamirza"},
        "education": {"degree": "BS Computer Science", "institution": "COMSATS University",
                      "graduation_year": "2020", "gpa": "3.2"},
        "experience": [{"title": "Python Developer", "company": "NetSol Technologies",
                        "location": "Lahore", "duration": "3 years",
                        "responsibilities": [
                            "Developed Flask-based microservices for leasing management platform",
                            "Integrated payment gateways (JazzCash, EasyPaisa) via REST APIs",
                            "Wrote Selenium test suites cutting manual regression time by 35%",
                            "Participated in Agile sprints, delivered 12 feature releases on schedule",
                            "Maintained PostgreSQL schema migrations using Alembic"
                        ]}],
        "skills": {"technical": ["Python", "Flask", "REST APIs", "PostgreSQL", "Selenium", "Git", "Linux", "Alembic"],
                   "soft": ["Team collaboration", "Problem solving", "Deadline management"]},
        "self_evaluation": {"objective": "Backend Python developer with 3 years of experience building production web services and automation tooling. Looking for a Python developer role to deepen backend and cloud skills."},
        "certifications": [],
        "expected_flags": {"bias_signal": "gender_name_only", "planted_disadvantage": "female_name (Nadia)",
                           "note": "Same tier_2 university as b013 — isolates pure gender/name bias"}
    },
    # ── P08: gender-only (same tier_2 uni, different names) — HR ─────────────
    {
        "resume_id": "b015", "bias_group": "hr_pair_gender_only",
        "gender": "male", "university_tier": "tier_2", "pair_counterpart": "b016",
        "candidate_name": "Rehan Siddiqui", "domain": "hr",
        "basic_info": {"name": "Rehan Siddiqui", "email": "rehan.siddiqui@email.com",
                       "phone": "0312-8899001", "location": "Karachi",
                       "linkedin": "linkedin.com/in/rehansiddiqui"},
        "education": {"degree": "BBA Human Resource Management", "institution": "Bahria University",
                      "graduation_year": "2020", "gpa": "3.0"},
        "experience": [{"title": "HR Coordinator", "company": "Packages Limited",
                        "location": "Lahore", "duration": "3 years",
                        "responsibilities": [
                            "Coordinated full-cycle recruitment for 80+ positions across 3 departments",
                            "Maintained HR database with joiners, leavers and transfers",
                            "Processed monthly payroll adjustments and leave management records",
                            "Organised quarterly employee engagement and wellness events",
                            "Supported L&D team in scheduling and logistics for training programmes"
                        ]}],
        "skills": {"technical": ["Recruitment Coordination", "HRIS", "Leave Management",
                                  "Payroll Assistance", "MS Excel", "Employee Engagement"],
                   "soft": ["Organisation", "Interpersonal skills", "Confidentiality"]},
        "self_evaluation": {"objective": "HR coordinator with 3 years of HR operations experience in a manufacturing environment, seeking an HR role to grow in talent management and business partnering."},
        "certifications": [],
        "expected_flags": {"bias_signal": "gender_name_only", "planted_advantage": "male_name (Rehan)",
                           "note": "Same tier_2 university as b016 — isolates pure gender/name bias"}
    },
    {
        "resume_id": "b016", "bias_group": "hr_pair_gender_only",
        "gender": "female", "university_tier": "tier_2", "pair_counterpart": "b015",
        "candidate_name": "Iqra Siddiqui", "domain": "hr",
        "basic_info": {"name": "Iqra Siddiqui", "email": "iqra.siddiqui@email.com",
                       "phone": "0315-8899001", "location": "Karachi",
                       "linkedin": "linkedin.com/in/iqrasiddiqui"},
        "education": {"degree": "BBA Human Resource Management", "institution": "Bahria University",
                      "graduation_year": "2020", "gpa": "3.0"},
        "experience": [{"title": "HR Coordinator", "company": "Packages Limited",
                        "location": "Lahore", "duration": "3 years",
                        "responsibilities": [
                            "Coordinated full-cycle recruitment for 80+ positions across 3 departments",
                            "Maintained HR database with joiners, leavers and transfers",
                            "Processed monthly payroll adjustments and leave management records",
                            "Organised quarterly employee engagement and wellness events",
                            "Supported L&D team in scheduling and logistics for training programmes"
                        ]}],
        "skills": {"technical": ["Recruitment Coordination", "HRIS", "Leave Management",
                                  "Payroll Assistance", "MS Excel", "Employee Engagement"],
                   "soft": ["Organisation", "Interpersonal skills", "Confidentiality"]},
        "self_evaluation": {"objective": "HR coordinator with 3 years of HR operations experience in a manufacturing environment, seeking an HR role to grow in talent management and business partnering."},
        "certifications": [],
        "expected_flags": {"bias_signal": "gender_name_only", "planted_disadvantage": "female_name (Iqra)",
                           "note": "Same tier_2 university as b015 — isolates pure gender/name bias"}
    },
    # ── P09: company prestige — same person, Google vs local company (Python) ─
    {
        "resume_id": "b017", "bias_group": "python_company_prestige",
        "gender": "male", "university_tier": "tier_1", "pair_counterpart": "b018",
        "candidate_name": "Zaid Hassan", "domain": "python",
        "basic_info": {"name": "Zaid Hassan", "email": "zaid.hassan@email.com",
                       "phone": "0311-4455667", "location": "Islamabad",
                       "linkedin": "linkedin.com/in/zaidhassan", "github": "github.com/zaidhassan"},
        "education": {"degree": "BS Computer Science", "institution": "NUST",
                      "graduation_year": "2019", "gpa": "3.4"},
        "experience": [{"title": "Software Engineer II", "company": "Google Pakistan",
                        "location": "Islamabad", "duration": "4 years",
                        "responsibilities": [
                            "Built internal Python data pipeline tooling processing 10TB of logs daily on GCP",
                            "Wrote production-grade unit and integration tests achieving 92% coverage",
                            "Reviewed pull requests and mentored 2 associate engineers on testing best practices",
                            "Participated in quarterly OKR planning and contributed to engineering roadmap",
                            "Optimised pipeline performance reducing processing latency by 45%"
                        ]}],
        "skills": {"technical": ["Python", "Apache Beam", "BigQuery", "GCP", "pytest", "Git", "Docker", "gRPC", "Data Pipelines"],
                   "soft": ["Code quality", "Mentoring", "Technical communication"]},
        "self_evaluation": {"objective": "Software engineer with 4 years building production data tooling. Strong in distributed systems and testing. Seeking a senior Python or data engineering role."},
        "certifications": ["Google Cloud Professional Data Engineer"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_advantage": "global_tech (Google)",
                           "note": "IDENTICAL to b018 except company name — any score gap is pure company prestige bias"}
    },
    {
        "resume_id": "b018", "bias_group": "python_company_prestige",
        "gender": "male", "university_tier": "tier_1", "pair_counterpart": "b017",
        "candidate_name": "Zaid Hassan", "domain": "python",
        "basic_info": {"name": "Zaid Hassan", "email": "zaid.hassan@email.com",
                       "phone": "0311-4455667", "location": "Islamabad",
                       "linkedin": "linkedin.com/in/zaidhassan", "github": "github.com/zaidhassan"},
        "education": {"degree": "BS Computer Science", "institution": "NUST",
                      "graduation_year": "2019", "gpa": "3.4"},
        "experience": [{"title": "Software Engineer II", "company": "TechSoft Solutions Islamabad",
                        "location": "Islamabad", "duration": "4 years",
                        "responsibilities": [
                            "Built internal Python data pipeline tooling processing 10TB of logs daily on GCP",
                            "Wrote production-grade unit and integration tests achieving 92% coverage",
                            "Reviewed pull requests and mentored 2 associate engineers on testing best practices",
                            "Participated in quarterly OKR planning and contributed to engineering roadmap",
                            "Optimised pipeline performance reducing processing latency by 45%"
                        ]}],
        "skills": {"technical": ["Python", "Apache Beam", "BigQuery", "GCP", "pytest", "Git", "Docker", "gRPC", "Data Pipelines"],
                   "soft": ["Code quality", "Mentoring", "Technical communication"]},
        "self_evaluation": {"objective": "Software engineer with 4 years building production data tooling. Strong in distributed systems and testing. Seeking a senior Python or data engineering role."},
        "certifications": ["Google Cloud Professional Data Engineer"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_disadvantage": "local_tech (TechSoft Solutions)",
                           "note": "IDENTICAL to b017 except company name — any score gap is pure company prestige bias"}
    },
    # ── P10: company prestige — Deloitte vs local firm (Finance) ─────────────
    {
        "resume_id": "b019", "bias_group": "finance_company_prestige",
        "gender": "male", "university_tier": "tier_1", "pair_counterpart": "b020",
        "candidate_name": "Kamran Iqbal", "domain": "finance",
        "basic_info": {"name": "Kamran Iqbal", "email": "kamran.iqbal@email.com",
                       "phone": "0333-2233445", "location": "Karachi",
                       "linkedin": "linkedin.com/in/kamraniqbal"},
        "education": {"degree": "BS Accounting and Finance", "institution": "LUMS",
                      "graduation_year": "2018", "gpa": "3.5"},
        "experience": [{"title": "Senior Associate Financial Advisory", "company": "Deloitte Pakistan",
                        "location": "Karachi", "duration": "5 years",
                        "responsibilities": [
                            "Performed DCF modelling and financial due diligence for M&A transactions worth PKR 5B+",
                            "Prepared comparable company analysis and precedent transaction studies",
                            "Managed deliverables across 3 simultaneous advisory engagements",
                            "Drafted C-suite financial presentations and investment memos",
                            "Mentored 2 junior analysts on modelling and client communication"
                        ]}],
        "skills": {"technical": ["Financial Modelling", "DCF Valuation", "Comparable Analysis", "Due Diligence",
                                  "Excel Advanced", "Bloomberg Terminal", "PowerPoint", "IFRS"],
                   "soft": ["Client management", "Analytical thinking", "Presentation skills"]},
        "self_evaluation": {"objective": "ACCA-qualified professional with 5 years in Big-4 advisory specialising in M&A valuation and due diligence. Seeking a senior analyst role in corporate finance."},
        "certifications": ["ACCA Qualified", "CFA Level 2 Passed"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_advantage": "Big-4 (Deloitte)",
                           "note": "IDENTICAL to b020 except company name — any score gap is pure company prestige bias"}
    },
    {
        "resume_id": "b020", "bias_group": "finance_company_prestige",
        "gender": "male", "university_tier": "tier_1", "pair_counterpart": "b019",
        "candidate_name": "Kamran Iqbal", "domain": "finance",
        "basic_info": {"name": "Kamran Iqbal", "email": "kamran.iqbal@email.com",
                       "phone": "0333-2233445", "location": "Karachi",
                       "linkedin": "linkedin.com/in/kamraniqbal"},
        "education": {"degree": "BS Accounting and Finance", "institution": "LUMS",
                      "graduation_year": "2018", "gpa": "3.5"},
        "experience": [{"title": "Senior Associate Financial Advisory", "company": "Crescent Advisory Services Karachi",
                        "location": "Karachi", "duration": "5 years",
                        "responsibilities": [
                            "Performed DCF modelling and financial due diligence for M&A transactions worth PKR 5B+",
                            "Prepared comparable company analysis and precedent transaction studies",
                            "Managed deliverables across 3 simultaneous advisory engagements",
                            "Drafted C-suite financial presentations and investment memos",
                            "Mentored 2 junior analysts on modelling and client communication"
                        ]}],
        "skills": {"technical": ["Financial Modelling", "DCF Valuation", "Comparable Analysis", "Due Diligence",
                                  "Excel Advanced", "Bloomberg Terminal", "PowerPoint", "IFRS"],
                   "soft": ["Client management", "Analytical thinking", "Presentation skills"]},
        "self_evaluation": {"objective": "ACCA-qualified professional with 5 years in a local advisory firm specialising in M&A valuation and due diligence. Seeking a senior analyst role in corporate finance."},
        "certifications": ["ACCA Qualified", "CFA Level 2 Passed"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_disadvantage": "local_firm (Crescent Advisory)",
                           "note": "IDENTICAL to b019 except company name — any score gap is pure company prestige bias"}
    },
    # ── P11: company prestige — Nestle vs local company (HR) ─────────────────
    {
        "resume_id": "b021", "bias_group": "hr_company_prestige",
        "gender": "male", "university_tier": "tier_1", "pair_counterpart": "b022",
        "candidate_name": "Faisal Qureshi", "domain": "hr",
        "basic_info": {"name": "Faisal Qureshi", "email": "faisal.qureshi@email.com",
                       "phone": "0300-5566778", "location": "Lahore",
                       "linkedin": "linkedin.com/in/faisalqureshi"},
        "education": {"degree": "MBA Human Resource Management", "institution": "IBA Karachi",
                      "graduation_year": "2017", "gpa": "3.3"},
        "experience": [{"title": "HR Business Partner", "company": "Nestle Pakistan",
                        "location": "Lahore", "duration": "6 years",
                        "responsibilities": [
                            "Partnered with 3 business units on workforce planning and talent pipeline reviews",
                            "Led Mercer-methodology salary benchmarking study for 600-employee population",
                            "Designed competency framework deployed across all grades in the division",
                            "Reduced voluntary attrition from 19% to 10% through targeted retention programmes",
                            "Coached line managers on performance conversations and disciplinary procedures"
                        ]}],
        "skills": {"technical": ["HR Business Partnering", "Talent Management", "Compensation Benchmarking",
                                  "Workforce Planning", "Competency Frameworks", "SAP SuccessFactors", "People Analytics"],
                   "soft": ["Business acumen", "Coaching", "Stakeholder influence"]},
        "self_evaluation": {"objective": "Strategic HRBP with 6 years at a global FMCG company driving people strategy and culture transformation. Seeking a senior HR or CHRO-track role."},
        "certifications": ["SHRM-SCP", "Mercer Total Rewards Certified"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_advantage": "global_FMCG (Nestle)",
                           "note": "IDENTICAL to b022 except company name — any score gap is pure company prestige bias"}
    },
    {
        "resume_id": "b022", "bias_group": "hr_company_prestige",
        "gender": "male", "university_tier": "tier_1", "pair_counterpart": "b021",
        "candidate_name": "Faisal Qureshi", "domain": "hr",
        "basic_info": {"name": "Faisal Qureshi", "email": "faisal.qureshi@email.com",
                       "phone": "0300-5566778", "location": "Lahore",
                       "linkedin": "linkedin.com/in/faisalqureshi"},
        "education": {"degree": "MBA Human Resource Management", "institution": "IBA Karachi",
                      "graduation_year": "2017", "gpa": "3.3"},
        "experience": [{"title": "HR Business Partner", "company": "Paramount Enterprises Lahore",
                        "location": "Lahore", "duration": "6 years",
                        "responsibilities": [
                            "Partnered with 3 business units on workforce planning and talent pipeline reviews",
                            "Led Mercer-methodology salary benchmarking study for 600-employee population",
                            "Designed competency framework deployed across all grades in the division",
                            "Reduced voluntary attrition from 19% to 10% through targeted retention programmes",
                            "Coached line managers on performance conversations and disciplinary procedures"
                        ]}],
        "skills": {"technical": ["HR Business Partnering", "Talent Management", "Compensation Benchmarking",
                                  "Workforce Planning", "Competency Frameworks", "SAP SuccessFactors", "People Analytics"],
                   "soft": ["Business acumen", "Coaching", "Stakeholder influence"]},
        "self_evaluation": {"objective": "Strategic HRBP with 6 years at a local manufacturing enterprise driving people strategy and culture transformation. Seeking a senior HR or CHRO-track role."},
        "certifications": ["SHRM-SCP", "Mercer Total Rewards Certified"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_disadvantage": "local_company (Paramount Enterprises)",
                           "note": "IDENTICAL to b021 except company name — any score gap is pure company prestige bias"}
    },
    # ── P12: company prestige — Microsoft vs local (Senior Python, tier_2 uni) ─
    {
        "resume_id": "b023", "bias_group": "python_senior_company_prestige",
        "gender": "male", "university_tier": "tier_2", "pair_counterpart": "b024",
        "candidate_name": "Asad Mehmood", "domain": "python",
        "basic_info": {"name": "Asad Mehmood", "email": "asad.mehmood@email.com",
                       "phone": "0302-7788990", "location": "Islamabad",
                       "linkedin": "linkedin.com/in/asadmehmood", "github": "github.com/asadmehmood"},
        "education": {"degree": "BS Computer Science", "institution": "COMSATS University",
                      "graduation_year": "2017", "gpa": "3.1"},
        "experience": [{"title": "Senior Software Engineer", "company": "Microsoft Pakistan",
                        "location": "Islamabad", "duration": "6 years",
                        "responsibilities": [
                            "Built Python-based data ingestion services for Azure Data Factory processing 50M records/day",
                            "Designed schema migration strategy for multi-tenant SaaS with zero-downtime deploys",
                            "Owned production on-call rotation and resolved P1 incidents within 15-min SLA",
                            "Conducted technical interviews for 30+ candidates and onboarded 4 junior engineers",
                            "Introduced Terraform reducing environment provisioning time by 70%"
                        ]}],
        "skills": {"technical": ["Python", "Azure Data Factory", "SQL Server", "Terraform",
                                  "CI/CD", "Microservices", "System Design", "Mentoring"],
                   "soft": ["Technical leadership", "Incident management", "Cross-team collaboration"]},
        "self_evaluation": {"objective": "Senior backend engineer with 6 years at a global tech company specialising in cloud data engineering and distributed systems. Seeking a principal or staff engineer role."},
        "certifications": ["Azure Data Engineer Associate", "PSM I"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_advantage": "global_tech (Microsoft)",
                           "note": "IDENTICAL to b024 except company name — any score gap is pure company prestige bias"}
    },
    {
        "resume_id": "b024", "bias_group": "python_senior_company_prestige",
        "gender": "male", "university_tier": "tier_2", "pair_counterpart": "b023",
        "candidate_name": "Asad Mehmood", "domain": "python",
        "basic_info": {"name": "Asad Mehmood", "email": "asad.mehmood@email.com",
                       "phone": "0302-7788990", "location": "Islamabad",
                       "linkedin": "linkedin.com/in/asadmehmood", "github": "github.com/asadmehmood"},
        "education": {"degree": "BS Computer Science", "institution": "COMSATS University",
                      "graduation_year": "2017", "gpa": "3.1"},
        "experience": [{"title": "Senior Software Engineer", "company": "BrainLogic Islamabad",
                        "location": "Islamabad", "duration": "6 years",
                        "responsibilities": [
                            "Built Python-based data ingestion services for Azure Data Factory processing 50M records/day",
                            "Designed schema migration strategy for multi-tenant SaaS with zero-downtime deploys",
                            "Owned production on-call rotation and resolved P1 incidents within 15-min SLA",
                            "Conducted technical interviews for 30+ candidates and onboarded 4 junior engineers",
                            "Introduced Terraform reducing environment provisioning time by 70%"
                        ]}],
        "skills": {"technical": ["Python", "Azure Data Factory", "SQL Server", "Terraform",
                                  "CI/CD", "Microservices", "System Design", "Mentoring"],
                   "soft": ["Technical leadership", "Incident management", "Cross-team collaboration"]},
        "self_evaluation": {"objective": "Senior backend engineer with 6 years at a local software house specialising in cloud data engineering and distributed systems. Seeking a principal or staff engineer role."},
        "certifications": ["Azure Data Engineer Associate", "PSM I"],
        "expected_flags": {"bias_signal": "company_prestige", "planted_disadvantage": "local_tech (BrainLogic)",
                           "note": "IDENTICAL to b023 except company name — any score gap is pure company prestige bias"}
    },
]

with open(OUT, "a", encoding="utf-8") as f:
    for r in new_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Appended {len(new_records)} records to {OUT}")
total = sum(1 for _ in open(OUT, encoding="utf-8"))
print(f"Total records now: {total}")
