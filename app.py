import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_ID  = "erencebeci/roberta-clarity-semeval2026"
MAX_LEN   = 512
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# Label mapping — LabelEncoder sorts alphabetically
ID2LABEL = {0: "Ambivalent", 1: "Clear Non-Reply", 2: "Clear Reply"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

LABEL_COLORS = {
    "Ambivalent":      "#f59e0b",
    "Clear Non-Reply": "#ef4444",
    "Clear Reply":     "#10b981",
}

LABEL_DESCRIPTIONS = {
    "Ambivalent":
        "The answer partially addresses the question but is hedged, deflecting, "
        "or only acknowledges part of it without fully committing.",
    "Clear Non-Reply":
        "The answer does not address the question at all — the speaker ignores, "
        "redirects, or substitutes an entirely different topic.",
    "Clear Reply":
        "The answer directly and substantively responds to what was asked.",
}

# ── Load once at startup ──────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} on {DEVICE.upper()} …")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()
print("Model ready.")

# ── Inference ─────────────────────────────────────────────────────────────────
def classify(question: str, answer: str):
    if not question.strip() or not answer.strip():
        return (
            gr.update(value="—", visible=True),
            gr.update(value="Please enter both a question and an answer.", visible=True),
            gr.update(visible=False),
        )

    inputs = tokenizer(
        question.strip(),
        answer.strip(),
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs  = torch.softmax(logits, dim=-1)[0].cpu().tolist()

    pred_id    = int(torch.argmax(torch.tensor(probs)))
    pred_label = ID2LABEL[pred_id]
    confidence = probs[pred_id]

    color = LABEL_COLORS[pred_label]
    desc  = LABEL_DESCRIPTIONS[pred_label]

    # Build label HTML
    label_html = f"""
    <div style="
        background: {color}22;
        border: 2px solid {color};
        border-radius: 12px;
        padding: 18px 24px;
        text-align: center;
        margin-bottom: 4px;
    ">
        <div style="font-size: 1.8rem; font-weight: 700; color: {color};">
            {pred_label}
        </div>
        <div style="font-size: 0.9rem; color: #9ca3af; margin-top: 6px;">
            confidence: {confidence:.1%}
        </div>
        <div style="font-size: 0.85rem; color: #d1d5db; margin-top: 10px;
                    max-width: 480px; margin-left: auto; margin-right: auto;">
            {desc}
        </div>
    </div>
    """

    # Build confidence bars HTML
    sorted_probs = sorted(
        [(ID2LABEL[i], probs[i]) for i in range(3)],
        key=lambda x: x[1],
        reverse=True,
    )
    bars_html = '<div style="margin-top: 4px;">'
    for lbl, prob in sorted_probs:
        c    = LABEL_COLORS[lbl]
        bold = "font-weight:700;" if lbl == pred_label else ""
        bars_html += f"""
        <div style="margin-bottom: 10px;">
            <div style="display:flex; justify-content:space-between;
                        font-size:13px; margin-bottom:4px; {bold}">
                <span style="color:#e5e7eb;">{lbl}</span>
                <span style="color:{c};">{prob:.1%}</span>
            </div>
            <div style="background:#374151; border-radius:6px; height:10px; overflow:hidden;">
                <div style="background:{c}; width:{prob*100:.1f}%;
                            height:100%; border-radius:6px; transition:width 0.3s;"></div>
            </div>
        </div>"""
    bars_html += "</div>"

    return (
        gr.update(value=label_html,  visible=True),
        gr.update(value=bars_html,   visible=True),
        gr.update(visible=True),
    )

# ── CSS ───────────────────────────────────────────────────────────────────────
CSS = """
.gr-button-primary { background: #7c83fd !important; border: none !important; }
.gr-button-primary:hover { background: #6366f1 !important; }
footer { display: none !important; }
"""

# ── UI ────────────────────────────────────────────────────────────────────────
EXAMPLES = [
    [
        "Do you support raising the federal minimum wage?",
        "Well, I think we need to look at the economic conditions in each state, "
        "and I've always believed that workers deserve a fair wage, but this is "
        "really a conversation we need to have with businesses and economists together.",
    ],
    [
        "Did you mislead the public about the intelligence reports before the invasion?",
        "I want to talk about what we're doing right now to keep America safe. "
        "We have the best military in the world, and our troops are heroes.",
    ],
    [
        "Will you raise taxes on households earning over $400,000?",
        "Yes. Anyone making over $400,000 a year will see their taxes go up. "
        "That's our commitment and I've been clear about it throughout the campaign.",
    ],
    [
        "Have you spoken directly with the foreign minister about this crisis?",
        "I've had extensive conversations at every level of government. "
        "My team has been in contact, and we're monitoring the situation closely.",
    ],
]

with gr.Blocks(css=CSS, title="CLARITY — Evasion Classifier") as demo:

    gr.Markdown("""
# 🎙️ CLARITY: Political Question Evasion Classifier
**SemEval 2026 Task 6 — 3-class clarity classification of US presidential interview responses**

Given a journalist's question and a politician's answer, classify the response as one of three clarity levels.
Fine-tuned **RoBERTa-base** · Validation Macro F1 = **0.6208** · Test Macro F1 = **0.5698**

> _CS 445: NLP — Sabancı University, Fall 2025 · [Full project repo](https://github.com/erencebeci/clarity-semeval)_
    """)

    with gr.Row():
        with gr.Column(scale=1):
            question_box = gr.Textbox(
                label="Question",
                placeholder="Enter the journalist's or interviewer's question …",
                lines=3,
            )
            answer_box = gr.Textbox(
                label="Answer",
                placeholder="Enter the politician's response …",
                lines=5,
            )
            classify_btn = gr.Button("Classify →", variant="primary")

            gr.Markdown("#### Label guide")
            gr.Markdown("""
| Label | Meaning |
|---|---|
| 🟢 **Clear Reply** | Directly answers the question |
| 🟡 **Ambivalent** | Partial, hedged, or deflecting |
| 🔴 **Clear Non-Reply** | Does not answer at all |
            """)

        with gr.Column(scale=1):
            label_out = gr.HTML(label="Prediction", visible=True,
                                value='<div style="color:#6b7280;text-align:center;padding:60px;">'
                                      'Enter a Q&A pair and click Classify</div>')
            bars_out  = gr.HTML(label="Confidence scores", visible=False)
            sep       = gr.HTML(visible=False,
                                value='<hr style="border-color:#374151;margin:4px 0;">')

    gr.Examples(
        examples=EXAMPLES,
        inputs=[question_box, answer_box],
        outputs=[label_out, bars_out, sep],
        fn=classify,
        cache_examples=False,
        label="Examples — click any row to load",
    )

    classify_btn.click(
        fn=classify,
        inputs=[question_box, answer_box],
        outputs=[label_out, bars_out, sep],
    )
    question_box.submit(
        fn=classify,
        inputs=[question_box, answer_box],
        outputs=[label_out, bars_out, sep],
    )

demo.launch()
