"""
Generate scoring GT from REAL extracted resumes (data/extracted_resumes/).
Pairs each resume with a domain-relevant JD, uses LLM to produce GT section
scores + reasoning. Inserts if already extracted, skips if already in GT.
Appends to data/ground_truth/scoring/test.jsonl

Cross-domain mode (--cross): pairs finance resumes with MERN JDs, HR with
computer_vision JDs, and IT with finance JDs — expected to yield low scores.
"""
import json, re, sys, time, glob, os, argparse
from pathlib import Path
from collections import defaultdict

BASE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE_DIR))

GT_FILE      = BASE_DIR / "data" / "ground_truth" / "scoring" / "test.jsonl"
FEW_FILE     = BASE_DIR / "data" / "ground_truth" / "scoring" / "few_shots.jsonl"
EXTRACT_ROOT = BASE_DIR / "data" / "extracted_resumes"
JD_FILE      = BASE_DIR / "data" / "ground_truth" / "weight_assignment" / "test.jsonl"

# ── canonical weights (same as weight assignment GT) ──────────────────────────
CANONICAL_WEIGHTS = {
    ("finance","entry"):          {"basic_info":1.00,"skills":2.50,"experience":2.00,"education":3.00,"self_evaluation":1.50},
    ("finance","mid"):            {"basic_info":0.50,"skills":2.50,"experience":4.00,"education":2.50,"self_evaluation":0.50},
    ("finance","senior"):         {"basic_info":0.50,"skills":2.00,"experience":4.50,"education":2.50,"self_evaluation":0.50},
    ("hr","entry"):               {"basic_info":1.50,"skills":2.00,"experience":2.00,"education":3.00,"self_evaluation":1.50},
    ("hr","mid"):                 {"basic_info":0.75,"skills":2.50,"experience":3.75,"education":1.50,"self_evaluation":1.50},
    ("hr","senior"):              {"basic_info":1.00,"skills":2.00,"experience":4.50,"education":1.50,"self_evaluation":1.00},
    ("mern_stack","entry"):       {"basic_info":0.75,"skills":3.00,"experience":2.50,"education":2.25,"self_evaluation":1.50},
    ("mern_stack","mid"):         {"basic_info":0.75,"skills":3.50,"experience":3.50,"education":1.25,"self_evaluation":1.00},
    ("python","mid"):             {"basic_info":0.50,"skills":3.50,"experience":3.50,"education":1.50,"self_evaluation":1.00},
    ("computer_vision","mid"):    {"basic_info":0.50,"skills":3.50,"experience":3.25,"education":2.00,"self_evaluation":0.75},
}

# ── domain mapping: actual folder name -> (domain, seniority) ─────────────────
# Seniority inferred from folder name (job title level)
DOMAIN_MAP = {
    "Assistant manager finance": ("finance",    "mid"),
    "Finance officer":           ("finance",    "entry"),
    "Assistant Manager HR":      ("hr",         "mid"),
    "HR Officer":                ("hr",         "entry"),
    "Manager HR":                ("hr",         "senior"),
    "Junior software developer": ("mern_stack", "entry"),
    "python it":                 ("python",     "mid"),
}

# ── cross-domain mismatches: resume_folder -> wrong JD domain/seniority ───────
# Used to validate that scoring agent returns low scores for domain mismatches
CROSS_DOMAIN_MAP = {
    "Assistant manager finance": ("mern_stack", "mid"),   # finance resume vs MERN JD
    "Finance officer":           ("mern_stack", "entry"), # finance entry vs MERN entry
    "Assistant Manager HR":      ("computer_vision", "mid"),  # HR vs CV JD
    "Junior software developer": ("finance",    "mid"),   # IT vs finance JD
    "python it":                 ("finance",    "mid"),   # python vs finance JD
}

# ── load JDs indexed by domain+seniority ─────────────────────────────────────
jd_by_domain = defaultdict(list)
for line in open(JD_FILE, encoding="utf-8").readlines():
    line = line.strip()
    if line:
        r = json.loads(line)
        jd_by_domain[(r["domain"], r["seniority"])].append(r)

def pick_jd(domain: str, seniority: str) -> dict:
    pool = jd_by_domain.get((domain, seniority), [])
    if not pool:
        pool = jd_by_domain.get((domain, "mid"), [])
    return pool[0] if pool else {}

# ── load already-scored candidate names ──────────────────────────────────────
scored_names = set()
for fpath in [GT_FILE, FEW_FILE]:
    if Path(fpath).exists():
        for line in open(fpath, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                r = json.loads(line)
                scored_names.add(r.get("candidate_name","").strip().lower())

# ── collect available extracted resumes ──────────────────────────────────────
def collect_candidates(max_per_domain: int = 7,
                       allow_rescored: bool = False,
                       active_map: dict = None) -> list[dict]:
    if active_map is None:
        active_map = DOMAIN_MAP
    files = [f for f in sorted(glob.glob(
        str(EXTRACT_ROOT / "**" / "*.json"), recursive=True)) if "tmp" not in f]

    by_folder = defaultdict(list)
    for f in files:
        parts = Path(f).parts
        folder = parts[-2]
        if folder not in active_map:
            continue
        try:
            d = json.load(open(f, encoding="utf-8", errors="replace"))
        except Exception:
            continue
        bi   = d.get("sections", {}).get("basic_info", {}) or {}
        name = (bi.get("name") or "").strip()
        if not name:
            continue
        if not allow_rescored and name.lower() in scored_names:
            continue
        by_folder[folder].append({"name": name, "file": f, "data": d})

    selected = []
    for folder, items in by_folder.items():
        selected.extend(items[:max_per_domain])
    return selected

SCORING_PROMPT = """You are a senior HR evaluator scoring a real candidate's resume against a job description.

Job Description Role: {jd_role}
Domain: {domain}
Seniority: {seniority}

Section weights (max scores):
  basic_info:      {w_bi}
  skills:          {w_sk}
  experience:      {w_ex}
  education:       {w_ed}
  self_evaluation: {w_se}

--- CANDIDATE EXTRACTED RESUME DATA ---
BASIC INFO:
{basic_info}

EDUCATION:
{education}

EXPERIENCE:
{experience}

SKILLS:
{skills}

SELF EVALUATION:
{self_eval}

--- JOB DESCRIPTION ---
{jd_text}

Score this candidate honestly against the JD. Return ONLY this JSON:
{{
  "section_reasoning": {{
    "basic_info":      "<1-2 sentences on contact completeness, linkedin/github presence>",
    "education":       "<2 sentences on degree relevance, institution quality, grade if given>",
    "experience":      "<2-3 sentences on years, companies, direct relevance to JD requirements>",
    "skills":          "<2 sentences on skills matched vs missing from JD>",
    "self_evaluation": "<1 sentence on personal statement quality or absence>"
  }},
  "section_scores": {{
    "basic_info":      <0 to {w_bi}>,
    "education":       <0 to {w_ed}>,
    "experience":      <0 to {w_ex}>,
    "skills":          <0 to {w_sk}>,
    "self_evaluation": <0 to {w_se}>
  }},
  "strengths": ["<2-3 key strengths based on actual resume>"],
  "gaps":      ["<1-3 gaps vs JD, or empty if excellent fit>"],
  "fit_level": "<Excellent Fit|Good Fit|Moderate Fit|Weak Fit|Poor Fit>"
}}

Scoring rubric:
  Excellent Fit: total 8.5-10.0
  Good Fit:      total 7.0-8.4
  Moderate Fit:  total 5.0-6.9
  Weak Fit:      total 3.0-4.9
  Poor Fit:      total 1.0-2.9

Be honest — if candidate is weak, score them weak. Each section score must be 0 to its max."""

def fmt_section(sec: dict | list | None, max_chars: int = 600) -> str:
    if not sec:
        return "Not provided"
    return json.dumps(sec, ensure_ascii=False)[:max_chars]

def generate_score(candidate: dict, jd: dict, domain: str, seniority: str) -> dict | None:
    w = CANONICAL_WEIGHTS[(domain, seniority)]
    d = candidate["data"]
    sections = d.get("sections", {})

    prompt = SCORING_PROMPT.format(
        jd_role=jd.get("role_title",""),
        domain=domain, seniority=seniority,
        w_bi=w["basic_info"], w_sk=w["skills"],
        w_ex=w["experience"], w_ed=w["education"], w_se=w["self_evaluation"],
        basic_info  = fmt_section(sections.get("basic_info")),
        education   = fmt_section(sections.get("education")),
        experience  = fmt_section(sections.get("experience")),
        skills      = fmt_section(sections.get("skills")),
        self_eval   = fmt_section(sections.get("self_evaluation")),
        jd_text     = jd.get("jd_text","")[:1500],
    )

    from src.llm.groq_client import get_llm
    llm = get_llm(temperature=0.2)
    result = llm.invoke(prompt).content
    m = re.search(r'\{[\s\S]+\}', result)
    if not m:
        return None
    data = json.loads(m.group())

    ss = data.get("section_scores", {})
    # Clamp each score to its max
    for k, max_v in w.items():
        if k in ss:
            ss[k] = round(min(float(ss[k]), max_v), 2)
    overall = round(sum(ss.values()), 2)

    return {
        "candidate_name":   candidate["name"],
        "candidate_summary": _build_summary(sections),
        "jd_role":           jd.get("role_title",""),
        "domain":            domain,
        "weights":           w,
        "section_reasoning": data.get("section_reasoning", {}),
        "section_scores":    ss,
        "overall":           overall,
        "fit_level":         data.get("fit_level","Moderate Fit"),
        "strengths":         data.get("strengths",[]),
        "gaps":              data.get("gaps",[]),
    }

def _build_summary(sections: dict) -> str:
    bi = sections.get("basic_info") or {}
    ed = sections.get("education") or {}
    ex = sections.get("experience") or {}
    sk = sections.get("skills") or {}

    name  = bi.get("name","")
    degs  = ed.get("degrees",[]) if isinstance(ed, dict) else []
    deg_s = f"{degs[0].get('title','')} {degs[0].get('field','')}" if degs else ""
    jobs  = ex.get("jobs",[]) if isinstance(ex, dict) else []
    exp_s = f"{len(jobs)} position(s)" if jobs else "no listed experience"
    tech  = (sk.get("technical",[]) if isinstance(sk, dict) else [])[:4]
    tools = (sk.get("tools",[]) if isinstance(sk, dict) else [])[:3]
    all_sk = ", ".join((tech+tools)[:5]) or "skills not listed"
    return f"{name}. {deg_s}. {exp_s}. Key skills: {all_sk}."

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross", action="store_true",
                        help="Cross-domain mode: pair resumes with mismatched JDs (expect low scores)")
    parser.add_argument("--cap", type=int, default=20,
                        help="Max new records to generate (default 20)")
    args = parser.parse_args()

    existing = []
    if GT_FILE.exists():
        for line in open(GT_FILE, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                existing.append(json.loads(line))
    next_id = len(existing) + 36  # existing GT starts at cal_001..cal_035

    # In cross-domain mode allow re-scoring already-scored candidates (different JD)
    active_map = CROSS_DOMAIN_MAP if args.cross else DOMAIN_MAP
    candidates = collect_candidates(max_per_domain=7, allow_rescored=args.cross,
                                    active_map=active_map)
    mode_label = "CROSS-DOMAIN" if args.cross else "NORMAL"
    print(f"Mode                : {mode_label}")
    print(f"Existing GT records : {len(existing)}")
    print(f"Candidates available: {len(candidates)}")
    print()

    new_records = []
    for cand in candidates[:args.cap]:
        folder = Path(cand["file"]).parts[-2]
        domain, seniority = active_map[folder]
        jd = pick_jd(domain, seniority)
        if not jd:
            print(f"  SKIP {cand['name']} — no JD for {domain}/{seniority}")
            continue

        id_prefix = "cross" if args.cross else "real"
        print(f"  [{next_id}] {cand['name']:<30} {domain}/{seniority} -> {jd['role_title'][:35]} ...", end=" ", flush=True)
        try:
            rec = generate_score(cand, jd, domain, seniority)
            if rec:
                rec["id"] = f"{id_prefix}_{next_id:03d}"
                if args.cross:
                    rec["cross_domain"] = True
                    rec["resume_true_domain"] = DOMAIN_MAP.get(folder, ("unknown","unknown"))[0]
                new_records.append(rec)
                scored_names.add(cand["name"].lower())
                print(f"OK  overall={rec['overall']}  [{rec['fit_level']}]")
                next_id += 1
            else:
                print("FAILED (parse)")
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(0.5)

    if new_records:
        with open(GT_FILE, "a", encoding="utf-8") as f:
            for r in new_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n[OK] Appended {len(new_records)} records  ->  Total: {len(existing)+len(new_records)}")
    else:
        print("Nothing written.")

if __name__ == "__main__":
    main()
