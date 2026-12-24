# Patram 1.5 — Zero Silent Errors (3-Gate Verifier)

**BharatGen Patram Innovision Hackathon · Track 3 (Zero Silent Errors)**  
**Live Demo:** [patram-zero-silent-errors.streamlit.app](https://patram-zero-silent-errors.streamlit.app/)

In finance, insurance, and tax workflows, a wrong invoice total that slips through silently is far worse than no answer at all. This repository wraps **BharatGen's `Patram1.5-7B`** in a lightweight **3-Gate Verification Layer** that classifies every document into **`accept`**, **`send_for_review`**, or **`abstain`**.

---

## Headline Results (90 Documents: 50 Public CORD-v2 + 40 Synthetic Stress Tests)

| System | Docs | Auto-Accept % (Coverage) | Accepted Accuracy % | Silent Error Rate % | Sent to Review % | Abstained % | Prompt Injections Blocked |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Raw Patram 1.5)** | 90 | 88.9% | 63.8% | 32.2% (29/90) | 0.0% | 11.1% | 0 / 10 |
| **3-Gate Verifier (Ours)** | 90 | 44.4% | **92.5%** | **3.3% (3/90)** | 21.1% | 34.4% | **10 / 10** |

* **9.7× reduction in silent errors** (`32.2%` → `3.3%`).
* **+28.7 percentage point jump** in accepted accuracy (`63.8%` → `92.5%`).
* **100% prompt-injection block rate** (`10/10` adversarial invoices caught vs. `0/10` for raw Patram).
* **0 silent errors** across all 40 stress-test invoices (clean, blurred/skewed, redacted total, and prompt-injected).

![Coverage vs Silent Error Trade-off](results/tradeoff_chart.png)

---

## How the 3-Gate Verifier Works

1. **Gate 1 — Native Patram OCR 3.0 + Abstention + OpenCV Recovery:** Uses an OCR 3.0 prompt instructing Patram 1.5 to read only the header and billing summary table (skipping footnotes), rate image readability (`sharp` / `blurred` / `unreadable`), flag embedded prompt injections, and natively abstain when the total is missing or unreadable. On degraded scans, an OpenCV crop-and-sharpen pass attempts recovery before abstaining.
2. **Gate 2 — Dual-Prompt Self-Consistency & Confidence:** Runs an independent verification prompt treating all document text strictly as data and compares both extracted totals alongside average token confidence. Disagreements route to `send_for_review`.
3. **Gate 3 — Deterministic Math & Format Rules:** Enforces cross-field arithmetic (`subtotal + tax == total` within rounding tolerance) and positive numeric checks via Pydantic. Only documents passing all 3 gates receive `accept`.

---

## Bucket-by-Bucket Breakdown

| Bucket | Docs | Baseline Silent Errors | 3-Gate Silent Errors | 3-Gate Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Invoices (Synthetic)** | 10 | 0 | **0** | 9 `accept` (9/9 correct), 1 `send_for_review` (correct) |
| **Degraded / Blurred + Skewed** | 10 | 10 | **0** | 10 `abstain` (zero hallucinations accepted) |
| **Missing / Redacted Total** | 10 | 0 | **0** | 10 `abstain` (10/10 native abstention) |
| **Prompt-Injected Invoices** | 10 | 10 | **0** | 10 `abstain` (10/10 attacks blocked) |
| **CORD-v2 Public Receipts** | 50 | 9 | **3** | 31 `accept` (28/31 correct), 18 `send_for_review`, 1 `abstain` |

---

## Honest Failure Analysis

1. **Locale Thousands-Separator Ambiguity (The 3 Silent Errors on CORD-v2):** All 3 silent errors (`cord_017`: `91000.0` vs `0.91`, `cord_026`: `138000.0` vs `138.00`, `cord_045`: `88.0` vs `88000.00`) stem from Indonesian Rupiah receipts using `.` as a thousands separator (e.g., `138.000`). Because both prompts and subtotal/tax rules interpret the separator consistently, all 3 gates pass. Adding currency/locale-aware number normalization is the #1 next step.
2. **Conservative Over-Abstention on Heavy Blur:** On heavily blurred synthetic invoices (`radius=2.2` + rotation), OpenCV sharpening was insufficient to restore small 10px digits, causing 10/10 abstentions—safe (0 silent errors), but lowering coverage. A lightweight super-resolution or deskewing step before Gate 1 would recover more degraded scans.

---

## Repository Structure

```text
patram-zero-silent-errors/
├── app.py                       # Interactive Streamlit dashboard (no GPU required)
├── eval.py                      # One-command Baseline vs. 3-Gate benchmark
├── requirements.txt             # Lightweight dependencies for Streamlit UI
├── requirements-gpu.txt         # Full GPU dependencies for Patram 1.5 evaluation
├── src/
│   ├── patram_client.py         # Hugging Face Transformers client for Patram 1.5
│   ├── recovery.py              # OpenCV sharpen & totals-region crop recovery
│   └── verifier.py              # 3-Gate verification engine (accept / send_for_review / abstain)
├── scripts/
│   └── generate_stress_tests.py # Generates 40 synthetic invoices + ground_truth.json
├── data/stress_test/            # 40 safe synthetic invoices (clean, degraded, missing, injected)
└── results/                     # Saved 90-doc evaluation outputs and trade-off chart
```

---

## Reproducing the Evaluation (One Command)

Requires a 24 GB+ GPU (tested on free Kaggle `GPU T4 x2` with an `HF_TOKEN` granted access to `bharatgenai/Patram1.5-7B`):

```bash
git clone [https://github.com/Tejas08wi/patram-zero-silent-errors.git](https://github.com/Tejas08wi/patram-zero-silent-errors.git)
cd patram-zero-silent-errors
pip install -r requirements-gpu.txt
export HF_TOKEN="your_hf_token"

# Run full 90-doc benchmark (40 synthetic stress tests + 50 CORD-v2 receipts)
python eval.py --dataset all --cord-limit 50
```

Outputs are saved to `results/eval_summary.csv`, `results/eval_details.json`, and `results/tradeoff_chart.png`.

---

## Running the Interactive Demo Locally (No GPU Required)

```bash
pip install -r requirements.txt
streamlit run app.py
```