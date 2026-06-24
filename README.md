# CLARITY — Evasion Classifier Demo

> Live demo for [CLARITY](https://github.com/erencebeci/clarity-semeval) — classify political question evasion in US presidential interview responses using fine-tuned RoBERTa-base.

**[🤗 Open on Hugging Face Spaces](https://huggingface.co/spaces/erencebeci/clarity-evasion-classifier)**

---

## What this demo does

Paste a journalist's question and a politician's answer — the model classifies the response into one of three clarity levels:

| Label | Meaning |
|---|---|
| 🟢 **Clear Reply** | Directly and substantively answers the question |
| 🟡 **Ambivalent** | Partial, hedged, or deflecting — acknowledges the question without fully committing |
| 🔴 **Clear Non-Reply** | Does not address the question at all — redirects or substitutes a different topic |

---

## Model performance

Fine-tuned **RoBERTa-base** on the QEvasion dataset (3,448 Q&A pairs, 4 US presidents, 2006–2023):

| Split | Macro F1 |
|---|---|
| Validation | 0.6208 |
| Test | 0.5698 |
| Thomas et al. (2024) baseline | 0.44 |

Training used **Focal Loss** with dampened class weights to handle severe class imbalance (59% Ambivalent).

---

## Demo vs. full project

| | This demo | [Main project](https://github.com/erencebeci/clarity-semeval) |
|---|---|---|
| RoBERTa-base inference | ✅ | ✅ |
| Confidence scores per class | ✅ | — |
| **Longformer-base** | ❌ | ✅ |
| **DeBERTa-v3-large (team best, F1=0.62)** | ❌ | ✅ |
| EDA & per-president analysis | ❌ | ✅ |
| Full training pipeline + Focal Loss | ❌ | ✅ |

The demo serves RoBERTa-base only. The team's best model (DeBERTa-v3-large) and all training code are in the main project repo.

---

## Repo structure

clarity-demo/

├── app.py           # Gradio interface + inference

├── requirements.txt

└── README.md

Model weights load from HF Hub at startup — no weights stored in this repo.

---

## Run locally

```bash
git clone https://github.com/erencebeci/clarity-semeval-demo
cd clarity-semeval-demo
pip install -r requirements.txt
python app.py
```

Opens at `http://localhost:7860`.

---

## Main project

Full training pipeline, all models, EDA, and ablation:
**[github.com/erencebeci/clarity-semeval](https://github.com/erencebeci/clarity-semeval)**
