# Embeddings & Naming Convention Documentation

**Author:** Hassam Kafeel  
**Project:** Multi-Agent HR Recruitment System  
**Date:** March 28, 2025

---

## 📋 TABLE OF CONTENTS

1. [File Naming Convention](#file-naming-convention)
2. [Directory Structure](#directory-structure)
3. [Vector Database Collections](#vector-database-collections)
4. [Creating Embeddings](#creating-embeddings)
5. [Testing Embeddings](#testing-embeddings)
6. [Future Workflow](#future-workflow)

---

## 📝 FILE NAMING CONVENTION

### **Pattern:**
```
{task}_{scorer}_{dataset_split}.jsonl

Examples:
- jd_weights_hassam_few_shots.jsonl  ← Not used (we use hassam_few_shot_scores.jsonl)
- hassam_few_shot_scores.jsonl       ← Actual file name
- hassam_test_scores.jsonl           ← Actual file name
- hr_few_shot_scores.jsonl           ← Future HR scores
```

### **Score Files:**

| File Name | Description | Count | Location |
|-----------|-------------|-------|----------|
| `hassam_few_shot_scores.jsonl` | Your weights for 15 few-shot JDs | 15 | `data/ground_truth/weight_assignment/` |
| `hassam_test_scores.jsonl` | Your weights for 20 test JDs | 20 | `data/ground_truth/weight_assignment/` |
| `hr_few_shot_scores.jsonl` | HR expert weights for 15 JDs | 15 | `data/ground_truth/weight_assignment/` (future) |
| `hr_test_scores.jsonl` | HR expert weights for 20 JDs | 20 | `data/ground_truth/weight_assignment/` (future) |
| `final_consensus_scores.jsonl` | Consensus (avg of yours + HR) | 35 | `data/ground_truth/weight_assignment/` (future) |

### **Collection Names:**

| Collection Name | Description | Source File |
|-----------------|-------------|-------------|
| `jd_weights_hassam_few_shots` | Embeddings from your 15 few-shot scores | `hassam_few_shot_scores.jsonl` |
| `jd_weights_hr_few_shots` | Embeddings from HR's 15 few-shot scores | `hr_few_shot_scores.jsonl` (future) |
| `jd_weights_final_few_shots` | Embeddings from consensus scores | `final_consensus_scores.jsonl` (future) |
| `resume_extraction_few_shots` | Resume extraction examples | Future resume data |

---

## 📁 DIRECTORY STRUCTURE

```
C:\my_thesis_project\
│
├── data\
│   ├── datasets\
│   │   └── job_descriptions\
│   │       ├── all_jds.jsonl                    # All 35 generated JDs (no weights)
│   │       ├── few_shots.jsonl                  # First 15 JDs (no weights)
│   │       ├── test_set.jsonl                   # Last 20 JDs (no weights)
│   │       ├── dataset_generation_prompt.md     # Documentation
│   │       └── jd_generation_prompt.txt         # Prompt used
│   │
│   ├── ground_truth\
│   │   └── weight_assignment\
│   │       ├── scoring_prompt.txt               # Prompt used for scoring
│   │       ├── hassam_few_shot_scores.jsonl     # Your scores (15 JDs)
│   │       ├── hassam_test_scores.jsonl         # Your scores (20 JDs)
│   │       ├── hr_few_shot_scores.jsonl         # HR scores (future)
│   │       ├── hr_test_scores.jsonl             # HR scores (future)
│   │       └── final_consensus_scores.jsonl     # Consensus (future)
│   │
│   └── vector_db\
│       └── (ChromaDB files - auto-generated)
│           ├── chroma.sqlite3
│           └── (internal ChromaDB data)
│
├── scripts\
│   ├── validate_jds.py                          # Validate original JDs
│   ├── split_jd_dataset.py                      # Split into few-shots/test
│   ├── validate_hassam_scores.py                # Validate scored JDs
│   └── create_embeddings.py                     # Create ChromaDB embeddings
│
└── tests\
    └── test_embeddings.py                       # Test embedding quality
```

---

## 🗄️ VECTOR DATABASE COLLECTIONS

### **What is a Collection?**
A collection is like a separate table in ChromaDB. Each collection stores:
- **Documents:** The JD text (converted to vector embeddings)
- **Metadata:** Weights, domain, seniority, etc. (stored as-is)
- **IDs:** Unique identifiers (jd_001, jd_002, etc.)

### **Why Multiple Collections?**
Different scorers (you, HR, consensus) → Different collections → Compare agent performance

### **Current Collections:**

```
data/vector_db/
│
Collections (inside ChromaDB):
├── jd_weights_hassam_few_shots       ← From hassam_few_shot_scores.jsonl
├── jd_weights_hr_few_shots           ← From hr_few_shot_scores.jsonl (future)
└── jd_weights_final_few_shots        ← From final_consensus_scores.jsonl (future)
```

---

## 🚀 CREATING EMBEDDINGS

### **Command Syntax:**
```powershell
python scripts/create_embeddings.py \
    --input <filename>.jsonl \
    --collection <collection_name>
```

### **Examples:**

#### **1. Create Embeddings from Your Few-Shot Scores (NOW):**
```powershell
python scripts/create_embeddings.py \
    --input hassam_few_shot_scores.jsonl \
    --collection jd_weights_hassam_few_shots
```

**What it does:**
- Reads: `data/ground_truth/weight_assignment/hassam_few_shot_scores.jsonl`
- Creates: ChromaDB collection `jd_weights_hassam_few_shots`
- Stores: 15 JD embeddings with weight metadata

---

#### **2. Create Embeddings from HR Few-Shot Scores (LATER):**
```powershell
python scripts/create_embeddings.py \
    --input hr_few_shot_scores.jsonl \
    --collection jd_weights_hr_few_shots
```

---

#### **3. Create Embeddings from Consensus Scores (LATER):**
```powershell
python scripts/create_embeddings.py \
    --input final_consensus_scores.jsonl \
    --collection jd_weights_final_few_shots
```

---

### **What Gets Embedded?**

```json
Input File (hassam_few_shot_scores.jsonl):
{
  "jd_id": "jd_001",
  "jd_text": "We are seeking a Senior Python Engineer...",  ← THIS gets embedded
  "domain": "python",
  "seniority": "senior",
  "weights": {
    "basic_info": 0.5,
    "skills": 4.0,
    "experience": 4.5,
    "education": 0.5,
    "self_evaluation": 0.5
  }
}

ChromaDB Storage:
- Document: "We are seeking a Senior Python Engineer..." → [0.234, 0.876, ...] (vector)
- Metadata: {
    "jd_id": "jd_001",
    "domain": "python",
    "seniority": "senior",
    "weight_skills": 4.0,           ← Flattened for easy access
    "weight_experience": 4.5,
    ...
  }
```

---

## 🧪 TESTING EMBEDDINGS

### **Command:**
```powershell
pytest tests/test_embeddings.py -v
```

### **What It Tests:**

| Test | Description |
|------|-------------|
| `test_collection_exists` | Collection was created |
| `test_correct_number_of_documents` | 15 documents added |
| `test_documents_have_text` | JD text is present |
| `test_metadata_has_weights` | All 5 weight fields exist |
| `test_weights_sum_to_10` | Weights sum to 10.0 |
| `test_retrieval_returns_results` | Retrieval works |
| `test_retrieval_includes_weights` | Retrieved metadata has weights |
| `test_senior_retrieves_senior` | Senior queries find senior JDs |
| `test_technical_retrieves_technical` | Technical queries find technical roles |
| `test_distance_ordering` | Results ordered by similarity |

### **Expected Output:**
```
tests/test_embeddings.py::TestEmbeddings::test_collection_exists PASSED
tests/test_embeddings.py::TestEmbeddings::test_correct_number_of_documents PASSED
tests/test_embeddings.py::TestEmbeddings::test_metadata_has_weights PASSED
...
======================== 10 passed in 2.34s ========================
```

---

## 🔮 FUTURE WORKFLOW

### **When You Get HR Expert Scores:**

1. **Receive scored file from HR:**
   ```
   hr_few_shot_scores.jsonl (15 JDs with HR's weights)
   ```

2. **Save to:**
   ```
   data/ground_truth/weight_assignment/hr_few_shot_scores.jsonl
   ```

3. **Validate:**
   ```powershell
   # Create a validation script for HR scores
   python scripts/validate_hr_scores.py
   ```

4. **Create embeddings:**
   ```powershell
   python scripts/create_embeddings.py \
       --input hr_few_shot_scores.jsonl \
       --collection jd_weights_hr_few_shots
   ```

5. **Compare agent performance:**
   ```python
   # Agent can now use different ground truths
   agent_with_your_weights = WeightAssignAgent(collection="jd_weights_hassam_few_shots")
   agent_with_hr_weights = WeightAssignAgent(collection="jd_weights_hr_few_shots")
   
   # Compare which one performs better!
   ```

---

### **When You Need Resume Embeddings (Future):**

1. **Create resume extraction examples:**
   ```
   resume_extraction_examples.jsonl
   ```

2. **Save to:**
   ```
   data/ground_truth/extraction/resume_extraction_examples.jsonl
   ```

3. **Create embeddings:**
   ```powershell
   python scripts/create_embeddings.py \
       --input resume_extraction_examples.jsonl \
       --collection resume_extraction_few_shots
   ```

**Note:** May need to update `create_embeddings.py` to handle resume-specific fields

---

## 📊 LOGS

### **Console Output:**
- **Level:** INFO
- **What you see:** Clean progress messages

```
INFO: Loading scored JDs...
INFO: ✅ Loaded 15 scored JDs
INFO: Creating embeddings...
```

### **Log Files:**
- **Location:** `logs/database.log` or `logs/app.log`
- **Level:** DEBUG (everything)
- **What's logged:** Detailed information for debugging

```
2025-03-28 14:23:45 | DEBUG | Loaded jd_001: Senior Python Engineer
2025-03-28 14:23:45 | DEBUG | Weights: skills=4.0, exp=4.5
```

---

## ⚙️ CONFIGURATION

### **ChromaDB Location:**
```
data/vector_db/
```

### **Embedding Model:**
ChromaDB uses `sentence-transformers` (auto-configured)

### **Collection Persistence:**
All collections persist in `data/vector_db/` and survive restarts

---

## 🆘 TROUBLESHOOTING

### **Error: Collection not found**
```bash
# List all collections
python
>>> import chromadb
>>> client = chromadb.PersistentClient(path="data/vector_db")
>>> print(client.list_collections())
```

### **Error: File not found**
Check file paths:
- Input files: `data/ground_truth/weight_assignment/`
- Collection created in: `data/vector_db/`

### **Error: Weights don't sum to 10.0**
Validate before creating embeddings:
```powershell
python scripts/validate_hassam_scores.py --type few_shot
```

---

## 📚 QUICK REFERENCE

### **Create Embeddings:**
```powershell
python scripts/create_embeddings.py \
    --input hassam_few_shot_scores.jsonl \
    --collection jd_weights_hassam_few_shots
```

### **Test Embeddings:**
```powershell
pytest tests/test_embeddings.py -v
```

### **Validate Scores:**
```powershell
python scripts/validate_hassam_scores.py --type both
```

### **List Collections:**
```python
import chromadb
client = chromadb.PersistentClient(path="data/vector_db")
print([c.name for c in client.list_collections()])
```

---

## 🎯 REMEMBER

1. **One script for all embeddings:** `create_embeddings.py` works for JDs, resumes, any data
2. **Collections = Different ground truths:** Use different collections to compare
3. **Metadata includes weights:** Weights stored flat for easy retrieval
4. **Test before using:** Always run `test_embeddings.py` after creating
5. **Logs are your friend:** Check `logs/` for detailed debugging info

---

**End of Documentation**