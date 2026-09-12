# PCOS Risk Stratification — Explainable AI Decision Support Prototype

A research-grade prototype that predicts PCOS (Polycystic Ovary Syndrome) risk from clinical data, explains *why* it made that prediction using SHAP, and translates that explanation into plain-language summaries using an LLM — instead of behaving like a black box.

## Why this exists

Traditional ML classifiers for PCOS diagnosis tend to be accurate but opaque: they output a probability with no explanation of which factors drove it, which limits real clinical trust. This project explores whether combining a strong predictive model with explainability (SHAP) and constrained natural-language generation (Gemini) can produce a tool that is both accurate *and* interpretable.

This started as an independent project during a research internship, and has since been developed further on my own.

## Results

Evaluated on a 541-patient, 43-feature clinical dataset using stratified 5-fold cross-validation:

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 85.87% | 84.14% | 0.9265 |
| Decision Tree | 80.77% | 77.24% | 0.7989 |
| Random Forest | 89.36% | 81.38% | 0.9463 |
| **XGBoost (selected)** | 87.73% | **82.07%** | 0.9440 |

**XGBoost was selected over Random Forest despite slightly lower accuracy**, because it achieved higher recall — in a screening context, minimizing missed positive cases (false negatives) matters more than maximizing raw accuracy.

## How it works

```
Patient data (Streamlit form)
        ↓
XGBoost classifier → risk probability
        ↓
SHAP TreeExplainer → top feature contributions (per patient)
        ↓
Gemini API (prompt-constrained) → plain-language explanation for clinicians
        ↓
Streamlit dashboard (Doctor view + Patient view)
```

- **SMOTE** is applied only to the training set (after the train/test split) to correct class imbalance without leaking synthetic data into evaluation.
- **SHAP** generates per-patient local explanations (waterfall plots) as well as global feature importance.
- **Gemini** is restricted by prompt constraints to paraphrase SHAP output only — it is explicitly not permitted to generate independent diagnoses.

## Tech stack

Python · XGBoost · scikit-learn · imbalanced-learn (SMOTE) · SHAP · Streamlit · Google Gemini API

## Running locally

```bash
git clone https://github.com/AnamikaHarish/PCOS-Web-DSS.git
cd PCOS-Web-DSS
pip install -r requirements.txt
```

Add your own Gemini API key to `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "your-key-here"
```

Then run:
```bash
streamlit run app.py
```

## Scope and limitations (read this before judging it as production-ready)

- This is a **research prototype**, not a validated diagnostic tool. It has not been clinically tested and should not be used for real medical decisions.
- The "Doctor" / "Patient" login is a **role selector for the UI**, not a real authentication system — any non-empty username/password is accepted. This was a deliberate scope decision for a prototype, not an oversight, but it's worth knowing before assuming otherwise.
- SHAP values represent model attributions, not causal clinical evidence.
- Trained on a single public dataset; generalizability to other populations hasn't been tested.

## Future directions

- Formal comparative benchmarking against additional baseline models
- External/prospective clinical validation
- Real authentication if this were ever moved beyond prototype stage
