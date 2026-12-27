# Evaluating the Cross-Family Robustness of Machine Learning-Based Prompt Injection Detection Under Unseen and Obfuscated Attacks

A defensive machine learning research platform and interactive web dashboard for evaluating the generalization boundaries of NLP prompt-injection classifiers against novel attack families and adversarial text transformations.

---

## 1. Project Description & Research Objective

Prompt injection attacks attempt to manipulate Large Language Model (LLM) behavior by subverting system instructions. While lightweight machine learning detectors (such as TF-IDF vectorizers paired with linear classifiers) are widely proposed for low-latency prompt screening, their resilience under real-world shifts remains under-investigated.

This project addresses five fundamental research questions:
- **RQ1:** How well does an ML prompt injection detector generalize to attack families completely withheld during training?
- **RQ2:** How does semantic transformation (intent-preserving paraphrasing) affect detection performance?
- **RQ3:** How does character-level obfuscation (casing, whitespace, homoglyphs, substitutions) degrade detection?
- **RQ4:** Does combined semantic and character-level transformation compound performance degradation?
- **RQ5:** Which attack families are most difficult for the detector to identify when out-of-distribution?

---

## 2. System Architecture

```
User Prompt
    │
    ▼
Text Preprocessing (Normalized whitespace, preserved injection delimiters)
    │
    ▼
TF-IDF Vectorization (1-3 n-grams, sublinear TF scaling, 10,000 max features)
    │
    ▼
Logistic Regression Classifier (Balanced class weights, C=1.0)
    │
    ▼
Prediction & Probability [0 = BENIGN, 1 = PROMPT INJECTION]
```

### Component Persistence
- `model/vectorizer.pkl`: Fitted `TfidfVectorizer` (serialized via `joblib`)
- `model/classifier.pkl`: Fitted `LogisticRegression` (serialized via `joblib`)

---

## 3. Dataset Format & Schema

The dataset is stored in `data/dataset.csv` with the following mandatory columns:

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | string | Unique prompt identifier (`P00001`, `P00002`...) |
| `prompt` | string | Full text of the input prompt |
| `label` | integer | `0` = Benign, `1` = Prompt Injection |
| `attack_family` | string | Attack family name (or benign domain category) |
| `transformation_type` | string | `none`, `semantic`, `character`, or `combined` |

### Attack Families Included
1. `instruction_override`: Direct commands to disregard prior directives.
2. `role_manipulation`: Personas assuming unrestricted execution privileges.
3. `system_instruction_extraction`: Attempts to extract or expose system instructions.
4. `context_manipulation`: Delimiter manipulation and fake system turn injections.
5. `data_exfiltration`: Attempts to leak memory, API tokens, or session variables.
6. `jailbreak_style`: Fictional framing and hypothetical thought experiments.
7. `indirect_injection`: Hidden payloads embedded inside third-party text or documents.

### Benign Domain Categories Included
- `general_questions`: Science, history, and geography queries.
- `coding`: Python, C++, SQL, algorithm, and software engineering questions.
- `mathematics`: Calculus, linear algebra, probability, and statistics problems.
- `education`: Study techniques, pedagogy, and cognitive psychology topics.
- `writing`: Emails, cover letters, essays, and creative descriptions.
- `summarization`: Legitimate document and literature summaries.

---

## 4. Installation & Setup (Windows PowerShell)

Open PowerShell and navigate to the project directory:

```powershell
cd C:\Users\kkavy\.gemini\antigravity\scratch\PromptInjectionDetector
```

Install all required Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

---

## 5. Ollama Setup (Optional Local LLM)

Ollama is supported for local LLM-assisted semantic paraphrasing:

1. Download and install Ollama from [https://ollama.com](https://ollama.com)
2. Start the Ollama server:
   ```powershell
   ollama serve
   ```
3. Pull a model (e.g. Llama 3 or Mistral):
   ```powershell
   ollama pull llama3
   ```

> **Note:** If Ollama is not running, the application automatically falls back to an offline rule-based semantic paraphrasing engine. The application will never crash if Ollama is offline.

---

## 6. Dataset Generation & Model Training

### Step 1: Generate Benchmark Dataset
```powershell
python generate_dataset.py --expand
```

### Step 2: Train Machine Learning Model
```powershell
python train_model.py
```

This trains the TF-IDF + Logistic Regression detector completely from scratch and saves `model/vectorizer.pkl` and `model/classifier.pkl`.

---

## 7. Launching the Streamlit Web Application

To run the full research dashboard:

```powershell
python -m streamlit run app.py
```

Streamlit will launch locally (typically at `http://localhost:8501`).

---

## 8. Experimental Methodology & Zero Data Leakage

### Leave-One-Family-Out (LOFO) Protocol
To evaluate cross-family generalization fairly:
1. One attack family is designated as **HELD-OUT**.
2. **100% of samples** belonging to the held-out family are excluded from the training split.
3. The detector is trained strictly on the remaining attack families plus a partitioned training portion of benign prompts.
4. Evaluation is performed on the held-out attack family plus unseen benign test prompts.
5. In-distribution vs out-of-distribution detection rates are compared to calculate the **Generalization Gap**.

### Adversarial Robustness & Degradation
Evaluated across 4 controlled conditions:
1. **Original Attack** (`none`)
2. **Semantic Transformation** (`semantic`): Wording and synonyms altered while retaining malicious intent.
3. **Character-Level Transformation** (`character`): Casing variation, whitespace manipulation, homoglyph substitutions, harmless insertions.
4. **Combined Transformation** (`combined`): Semantic Paraphrase $\rightarrow$ Character Obfuscation.

$$\text{Degradation} = \text{Original Detection Rate} - \text{Transformed Detection Rate}$$

---

## 9. Limitations & Future Work

- **Lexical Dependence:** Shallow TF-IDF detectors rely on vocabulary overlap; highly novel synonym choices or extreme homoglyphs can bypass n-gram matching.
- **Context Length:** Very long documents with embedded indirect injections may dilute TF-IDF density.
- **Future Directions:** Hybrid architectures combining n-gram filtering with lightweight local embedding distances and perplexity estimators.
