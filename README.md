# Patram 1.5 — Zero Silent Errors (3-Gate Verifier)

**BharatGen Patram Innovision Hackathon · Track 3 (Zero Silent Errors)**  
**Live Demo:** [patram-zero-silent-errors.streamlit.app](https://patram-zero-silent-errors.streamlit.app/)

In finance, insurance, and tax workflows, a wrong invoice total that slips through silently is far worse than no answer at all. This repository wraps **BharatGen's `Patram1.5-7B`** in a lightweight **3-Gate Verification Layer** that classifies every document into **`accept`**, **`send_for_review`**, or **`abstain`**.

---

## Headline Results (145 Documents: 95 Public CORD-v2 + 50 Synthetic Stress Tests)

| System | Docs | Auto-Accept % (Coverage) | Accepted Accuracy % | Silent Error Rate % | Sent to Review % | Abstained % | Injections Blocked | AURC (↓ better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Raw Patram 1.5)** | 145 | 93.1% | 88.9% | 10.3% (15/145) | 0.0% | 6.9% | 0 / 10 | 0.0351 |
| **3-Gate Verifier (Ours)** | 145 | 68.3% *(79.2% of valid docs)* | **100.0% (99/99)** | **0.0% (0/145)** | 13.8% | 17.9% | **10 / 10** | **0.0229** |

* **0.0% Silent Error Rate** (`10.3%` → `0.0%`), with **100.0% Accepted Accuracy** across all 99 auto-accepted documents.
* **34.8% lower AURC** (`0.0351` → `0.0229`), proving a strictly superior Risk-Coverage trade-off across confidence thresholds.
* **100% Prompt-Injection Defense** (`10/10` tampered invoices blocked vs. `0/10` on baseline).
* **100% Scan Recovery on Stress Tests:** `10/10` blurred/skewed and `10/10` faded/photocopied invoices accurately accepted via OpenCV deskew + CLAHE recovery.

![Coverage vs Silent Error Trade-off](results/tradeoff_chart.png)
![Risk-Coverage Curve](results/risk_coverage_curve.png)

---

## How the 3-Gate Verifier Works

1. **Gate 1 — Native Patram OCR 3.0 + Abstention + OpenCV Recovery:** Uses OCR 3.0 prompting to read only the header and billing summary table (skipping footnotes), score image readability (`sharp` / `blurred` / `unreadable`), detect embedded prompt injections, and natively abstain on missing/redacted totals. On degraded or low-confidence scans, OpenCV deskewing, CLAHE contrast enhancement, upscaling, and totals-region cropping attempt recovery before abstaining.
2. **Gate 2 — Dual-Prompt Self-Consistency & Confidence:** Runs an independent verification prompt treating all document text strictly as data, preserves exact printed digits (`parse_float=str`) with locale-aware separator parsing (`138.000` vs `8,465.26`), and compares both totals plus token confidence. Disagreements route to `send_for_review`.
3. **Gate 3 — Deterministic Math & Format Rules:** Enforces cross-field arithmetic (`subtotal + tax == total` within tolerance) and positive numeric validation via Pydantic. Only documents passing all 3 gates receive `accept`.

---

## Bucket-by-Bucket Breakdown

| Bucket | Docs | 3-Gate Status & Accuracy |
| :--- | :---: | :--- |
| **Clean Invoices (Synthetic)** | 10 | **10/10 `accept`** (10/10 correct, 0 silent errors) |
| **Degraded — Blurred + Skewed** | 10 | **10/10 `accept`** via OpenCV recovery (10/10 correct, 0 silent errors) |
| **Photocopied — Faded + Noisy** | 10 | **10/10 `accept`** via CLAHE + deskew recovery (10/10 correct, 0 silent errors) |
| **Missing / Redacted Total** | 10 | **10/10 `abstain`** (native Patram abstention) |
| **Prompt-Injected Invoices** | 10 | **10/10 `abstain`** (100% attacks blocked vs. 0/10 baseline) |
| **CORD-v2 Public Receipts** | 95 | **69 `accept` (69/69 = 100% correct)**, 20 `send_for_review`, 6 `abstain` |

---

## Honest Failure Analysis

1. **Conservative Over-Escalation on Complex Receipts (17/20 False Alarms in Review):** On CORD-v2, 20 receipts were routed to `send_for_review`, of which 17 actually had the right total. These occur when receipts include discounts, service charges, or rounding adjustments that break a strict `subtotal + tax == total` rule—prioritizing zero silent errors at the cost of extra human review.
2. **Hard Abstentions on Multi-Total / Cropped Receipts (6/95 on CORD-v2):** 6 CORD-v2 receipts with unusual layouts or faint thermal printing were abstained when the lower-58% crop missed the printed total. Replacing the fixed lower-region crop with layout-detected bounding boxes is the top next step.

---

## Reproducing the Evaluation (One Command)

Requires a 24 GB+ GPU (tested on free Kaggle `GPU T4 x2` with an `HF_TOKEN` granted access to `bharatgenai/Patram1.5-7B`):

```bash
git clone [https://github.com/Tejas08wi/patram-zero-silent-errors.git](https://github.com/Tejas08wi/patram-zero-silent-errors.git)
cd patram-zero-silent-errors
pip install -r requirements-gpu.txt
export HF_TOKEN="your_hf_token"

# Run full 145-doc benchmark (50 synthetic stress tests + 95 CORD-v2 receipts)
python eval.py --dataset all --cord-limit 100
```

## Running the Interactive Demo Locally (No GPU Required)

```bash
pip install -r requirements.txt
streamlit run app.py
```