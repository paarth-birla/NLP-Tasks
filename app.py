"""
app.py
Main Streamlit application for the NLP Transformer Comparative Study.
Run with: streamlit run app.py
"""

import os
import json
import subprocess
import sys
import torch
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NLP Model Comparator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
ALL_MODELS = ["transformer", "seq2seq", "lstm", "gru"]
ALL_TASKS  = ["machine_translation", "summarization", "sentiment", "ner"]
TASK_LABELS = {
    "machine_translation": "🌐 Machine Translation",
    "summarization":       "📝 Text Summarization",
    "sentiment":           "😊 Sentiment Classification",
    "ner":                 "🏷️ Named Entity Recognition",
}
MODEL_LABELS = {
    "transformer": "🔷 Transformer",
    "seq2seq":     "🔶 Seq2Seq",
    "lstm":        "🟢 LSTM",
    "gru":         "🟣 GRU",
}
MODEL_COLORS = {
    "transformer": "#636EFA",
    "seq2seq":     "#EF553B",
    "lstm":        "#00CC96",
    "gru":         "#AB63FA",
}
RESULTS_DIR = "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #e0e0ff;
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #a0a8d4;
        font-size: 1.05rem;
        margin: 0.5rem 0 0 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e1e3f 0%, #252545 100%);
        border: 1px solid #3a3a6a;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.2);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 24px rgba(0,0,0,0.3); }
    .metric-val  { font-size: 2rem; font-weight: 700; color: #7dd3fc; }
    .metric-name { font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }
    .section-header {
        font-size: 1.3rem; font-weight: 600; color: #c7d2fe;
        border-left: 4px solid #6366f1; padding-left: 0.75rem;
        margin: 1.5rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab"] { font-size: 0.95rem; font-weight: 500; }
    .info-box {
        background: rgba(99,102,241,0.1);
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        font-size: 0.92rem;
        color: #c7d2fe;
    }
    .success-box {
        background: rgba(0,204,150,0.1);
        border: 1px solid rgba(0,204,150,0.3);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        color: #6ee7b7;
    }
    .stButton button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_results():
    """Load all training curves from results directory."""
    data = {}
    for model in ALL_MODELS:
        data[model] = {}
        for task in ALL_TASKS:
            path = os.path.join(RESULTS_DIR, model, task, "training_curves.json")
            if os.path.exists(path):
                with open(path) as f:
                    data[model][task] = json.load(f)
    return data


def has_results(results, model, task):
    return bool(results.get(model, {}).get(task))


def build_comparison_df(results):
    """Build a flat DataFrame with all test metrics for comparison."""
    rows = []
    for model in ALL_MODELS:
        for task in ALL_TASKS:
            r = results.get(model, {}).get(task, {})
            if not r:
                continue
            test = r.get("test_metrics", {})
            row = {"Model": MODEL_LABELS[model], "Task": TASK_LABELS[task]}
            row.update(test)
            rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔬 NLP Model Comparator")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "🚀 Train Models", "📊 Results", "📈 Training Curves", "🤖 Demo", "📄 Assignment Report"],
        index=0,
    )
    st.markdown("---")
    st.markdown(f"**Device:** `{DEVICE}`")
    st.markdown(f"**PyTorch:** `{torch.__version__}`")

results = load_results()
trained_count = sum(1 for m in ALL_MODELS for t in ALL_TASKS
                    if has_results(results, m, t))


# ══════════════════════════════════════════════════════════════════════════════
# HOME PAGE
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>🔬 NLP Transformer Comparative Study</h1>
        <p>Transformer · LSTM · GRU · Seq2Seq — across Machine Translation, Summarization, Sentiment & NER</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, (label, val) in zip(
        [c1, c2, c3, c4],
        [("Models", "4"), ("NLP Tasks", "4"), ("Metrics", "6"), ("Trained", str(trained_count))],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{val}</div>
            <div class="metric-name">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Architecture Overview</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class='info-box'>
        <b>🔷 Transformer</b><br>
        Multi-head self-attention + cross-attention, sinusoidal positional encoding,
        encoder-decoder with 2 layers, 4 heads, d_model=128.
        </div>
        <div class='info-box'>
        <b>🔶 Seq2Seq</b><br>
        Basic vanilla RNN encoder + vanilla RNN decoder without attention.
        Teacher forcing during training.
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='info-box'>
        <b>🟢 LSTM</b><br>
        Basic unidirectional LSTM encoder + LSTM decoder without attention.
        2 layers, hidden=256, embedding=128.
        </div>
        <div class='info-box'>
        <b>🟣 GRU</b><br>
        Basic unidirectional GRU encoder + GRU decoder without attention.
        2 layers, hidden=256, embedding=128.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Tasks & Metrics</div>", unsafe_allow_html=True)
    df_tasks = pd.DataFrame({
        "Task": ["Machine Translation", "Text Summarization", "Sentiment Classification", "NER"],
        "Dataset": ["opus_books (en→fr)", "CNN/DailyMail 3.0", "IMDB", "CoNLL-2003"],
        "Metrics": ["BLEU-4, ROUGE", "ROUGE-1/2/L", "Accuracy, F1", "F1, Precision, Recall"],
        "Type": ["Seq2Seq", "Seq2Seq", "Classification", "Token Classification"],
    })
    st.dataframe(df_tasks, use_container_width=True, hide_index=True)

    st.markdown("<div class='section-header'>Quick Start</div>", unsafe_allow_html=True)
    st.code("""# Quick smoke test (1 epoch, tiny data)
python train.py --model transformer --task sentiment --epochs 3 --subset 300

# Train all models on all tasks (small subset)
python train.py --model all --task all --epochs 5 --subset 500

# Evaluate saved checkpoints
python evaluate.py --model all --task all

# Launch Streamlit app
streamlit run app.py""", language="bash")


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN MODELS PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🚀 Train Models":
    st.markdown("<div class='main-header'><h1>🚀 Train Models</h1><p>Configure and launch model training</p></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        sel_model = st.selectbox("Model", ["all"] + ALL_MODELS,
                                  format_func=lambda x: MODEL_LABELS.get(x, "All Models"))
        sel_task  = st.selectbox("Task",  ["all"] + ALL_TASKS,
                                  format_func=lambda x: TASK_LABELS.get(x, "All Tasks"))
        epochs    = st.slider("Epochs", 1, 30, 5)
    with col2:
        subset    = st.number_input("Dataset Subset Size (0 = full)", 0, 10000, 300, step=100)
        batch     = st.select_slider("Batch Size", [8, 16, 32, 64], value=16)
        lr        = st.select_slider("Learning Rate", [1e-4, 5e-4, 1e-3, 5e-3], value=1e-3)
        debug     = st.checkbox("Debug Mode (1 epoch, subset=50)")
        force     = st.checkbox(
            "🔁 Force retrain (overwrite existing weights)",
            value=False,
            help="By default, models that already have a saved checkpoint are SKIPPED. "
                 "Check this box to retrain from scratch and overwrite saved weights.",
        )

    subset_arg = subset if subset > 0 else None

    cmd_parts = [
        sys.executable, "train.py",
        "--model", sel_model,
        "--task",  sel_task,
        "--epochs", str(epochs),
        "--batch",  str(batch),
        "--lr",     str(lr),
    ]
    if subset_arg:
        cmd_parts += ["--subset", str(subset_arg)]
    if debug:
        cmd_parts.append("--debug")
    if force:
        cmd_parts.append("--force")

    # ── Info banner about checkpoint skipping ───────────────────────────────
    if not force:
        st.info(
            "ℹ️ **Checkpoint skip is ON** — models that already have saved weights will be "
            "skipped automatically. Toggle **Force retrain** above to overwrite them.",
            icon=None,
        )


    st.markdown("**Command to run:**")
    st.code(" ".join(cmd_parts[1:]), language="bash")

    if st.button("▶ Start Training", type="primary", use_container_width=True):
        st.markdown("<div class='success-box'>Training started! See live progress below.</div>", unsafe_allow_html=True)
        
        # Real-time console output container
        console_container = st.empty()
        log_lines = []

        try:
            # Add -u flag for unbuffered output
            cmd_parts.insert(1, "-u")
            
            process = subprocess.Popen(
                cmd_parts,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            for line in process.stdout:
                log_lines.append(line)
                # Keep last 25 lines so UI doesn't lag too much
                display_text = "".join(log_lines[-25:])
                console_container.code(display_text, language="bash")
                
            process.wait()
            
            if process.returncode == 0:
                st.success("✅ Training complete!")
                st.balloons()
            else:
                st.error("❌ Training failed! Please check the logs above.")
                
        except Exception as e:
            st.error(f"Error launching training: {e}")

    st.markdown("---")
    st.markdown("### Training Status")
    status_rows = []
    for m in ALL_MODELS:
        for t in ALL_TASKS:
            ckpt = os.path.join(RESULTS_DIR, m, t, "best_model.pt")
            has_ckpt = os.path.exists(ckpt)
            has_curves = has_results(results, m, t)
            status_rows.append({
                "Model": MODEL_LABELS[m], "Task": TASK_LABELS[t],
                "Checkpoint": "✅" if has_ckpt else "—",
                "Curves": "✅" if has_curves else "—",
            })
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Results":
    st.markdown("<div class='main-header'><h1>📊 Comparative Results</h1><p>All models × all tasks</p></div>", unsafe_allow_html=True)

    df = build_comparison_df(results)
    if df.empty:
        st.warning("No results yet. Go to **Train Models** and train at least one model.")
    else:
        st.markdown("<div class='section-header'>Test Metrics Table</div>", unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("<div class='section-header'>Task-wise Comparison</div>", unsafe_allow_html=True)
        sel_task = st.selectbox("Select Task", ALL_TASKS, format_func=lambda x: TASK_LABELS[x])
        task_df  = df[df["Task"] == TASK_LABELS[sel_task]]

        if task_df.empty:
            st.info("No results for this task yet.")
        else:
            metric_cols = [c for c in task_df.columns if c not in ["Model", "Task"]]
            for metric in metric_cols:
                if metric in task_df.columns:
                    fig = px.bar(
                        task_df, x="Model", y=metric,
                        color="Model",
                        color_discrete_map={MODEL_LABELS[m]: MODEL_COLORS[m] for m in ALL_MODELS},
                        title=f"{metric.upper()} — {TASK_LABELS[sel_task]}",
                        template="plotly_dark",
                        text_auto=".4f",
                    )
                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        showlegend=False,
                        height=350,
                    )
                    st.plotly_chart(fig, use_container_width=True)

        st.markdown("<div class='section-header'>Model-wise Summary</div>", unsafe_allow_html=True)
        sel_model = st.selectbox("Select Model", ALL_MODELS, format_func=lambda x: MODEL_LABELS[x])
        model_df  = df[df["Model"] == MODEL_LABELS[sel_model]]
        if not model_df.empty:
            st.dataframe(model_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING CURVES PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Training Curves":
    st.markdown("<div class='main-header'><h1>📈 Training Curves</h1><p>Loss and metric trajectories per epoch</p></div>", unsafe_allow_html=True)

    sel_task = st.selectbox("Task", ALL_TASKS, format_func=lambda x: TASK_LABELS[x])
    show_models = st.multiselect("Models", ALL_MODELS, default=ALL_MODELS,
                                  format_func=lambda x: MODEL_LABELS[x])

    tab1, tab2 = st.tabs(["Loss Curves", "Metric Curves"])

    with tab1:
        fig_train = go.Figure()
        fig_val   = go.Figure()
        has_any   = False

        for model in show_models:
            r = results.get(model, {}).get(sel_task, {})
            if not r:
                continue
            has_any = True
            epochs = list(range(1, len(r["train_loss"]) + 1))
            color  = MODEL_COLORS[model]

            fig_train.add_trace(go.Scatter(
                x=epochs, y=r["train_loss"],
                name=MODEL_LABELS[model], line=dict(color=color, width=2.5),
                mode="lines+markers",
            ))
            fig_val.add_trace(go.Scatter(
                x=epochs, y=r["val_loss"],
                name=MODEL_LABELS[model], line=dict(color=color, width=2.5),
                mode="lines+markers",
            ))

        def style_fig(fig, title):
            fig.update_layout(
                title=title, xaxis_title="Epoch", yaxis_title="Loss",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,15,30,0.8)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=400,
            )

        if has_any:
            style_fig(fig_train, f"Training Loss — {TASK_LABELS[sel_task]}")
            style_fig(fig_val,   f"Validation Loss — {TASK_LABELS[sel_task]}")
            st.plotly_chart(fig_train, use_container_width=True)
            st.plotly_chart(fig_val,   use_container_width=True)
        else:
            st.info("No training data available. Train models first.")

    with tab2:
        # Collect all metric names for this task
        all_metric_names = set()
        for model in show_models:
            for epoch_metrics in results.get(model, {}).get(sel_task, {}).get("val_metrics", []):
                all_metric_names.update(epoch_metrics.keys())

        if not all_metric_names:
            st.info("No metric data yet. Train models first.")
        else:
            sel_metric = st.selectbox("Metric", sorted(all_metric_names))
            fig_metric = go.Figure()
            for model in show_models:
                r = results.get(model, {}).get(sel_task, {})
                if not r:
                    continue
                vals = [ep.get(sel_metric, None) for ep in r.get("val_metrics", [])]
                if any(v is not None for v in vals):
                    epochs = list(range(1, len(vals) + 1))
                    fig_metric.add_trace(go.Scatter(
                        x=epochs, y=vals, name=MODEL_LABELS[model],
                        line=dict(color=MODEL_COLORS[model], width=2.5),
                        mode="lines+markers",
                    ))
            fig_metric.update_layout(
                title=f"Validation {sel_metric.upper()} — {TASK_LABELS[sel_task]}",
                xaxis_title="Epoch", yaxis_title=sel_metric,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,15,30,0.8)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02), height=400,
            )
            st.plotly_chart(fig_metric, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# DEMO PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Demo":
    st.markdown("<div class='main-header'><h1>🤖 Live Demo</h1><p>Run inference with trained models</p></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        demo_model = st.selectbox("Model", ALL_MODELS, format_func=lambda x: MODEL_LABELS[x])
    with col2:
        demo_task  = st.selectbox("Task",  ALL_TASKS,  format_func=lambda x: TASK_LABELS[x])

    ckpt_path = os.path.join(RESULTS_DIR, demo_model, demo_task, "best_model.pt")
    if not os.path.exists(ckpt_path):
        st.warning(f"No checkpoint found for **{MODEL_LABELS[demo_model]}** on **{TASK_LABELS[demo_task]}**. Train this model first.")
    else:
        # Task-specific input UI
        if demo_task == "machine_translation":
            user_input = st.text_area("Enter English text to translate:", height=100,
                                       placeholder="The quick brown fox jumps over the lazy dog.")
        elif demo_task == "summarization":
            user_input = st.text_area("Enter article text to summarize:", height=150,
                                       placeholder="Paste a news article or long text here...")
        elif demo_task == "sentiment":
            user_input = st.text_area("Enter text for sentiment analysis:", height=80,
                                       placeholder="This movie was absolutely fantastic!")
        elif demo_task == "ner":
            user_input = st.text_area("Enter text for NER:", height=80,
                                       placeholder="John Smith works at Google in New York.")

        if st.button("▶ Run Inference", type="primary") and user_input.strip():
            with st.spinner("Loading model and running inference…"):
                try:
                    from utils.data_loader import load_task_data, get_ner_labels
                    from utils.preprocessing import (
                        build_vocabs_for_task, simple_tokenize, pad_sequences,
                        PAD_IDX, SOS_IDX, EOS_IDX,
                    )
                    from models.transformer_model import build_transformer
                    from models.seq2seq_model import build_seq2seq
                    from models.lstm_model import build_lstm
                    from models.gru_model import build_gru

                    MODEL_BUILDER_MAP = {
                        "transformer": build_transformer,
                        "seq2seq": build_seq2seq,
                        "lstm": build_lstm,
                        "gru": build_gru,
                    }

                    NER_LABEL_NAMES = get_ner_labels()
                    NUM_NER = len(NER_LABEL_NAMES)

                    # We need vocab — load tiny dataset to rebuild vocab
                    data = load_task_data(demo_task, subset_size=200)
                    vocabs = build_vocabs_for_task(demo_task, data)

                    num_classes = 2 if demo_task == "sentiment" else NUM_NER
                    build_fn = MODEL_BUILDER_MAP[demo_model]

                    if demo_task in ("machine_translation", "summarization"):
                        src_v, tgt_v = vocabs
                        model = build_fn(demo_task, len(src_v), tgt_vocab_size=len(tgt_v),
                                         num_classes=num_classes)
                    else:
                        model = build_fn(demo_task, len(vocabs), num_classes=num_classes)

                    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
                    model = model.to(DEVICE)
                    model.eval()

                    # Tokenize input
                    tokens = simple_tokenize(user_input)
                    vocab  = vocabs[0] if isinstance(vocabs, tuple) else vocabs
                    ids    = vocab.encode(tokens, add_sos=True, add_eos=True)
                    src, _ = pad_sequences([ids])
                    src    = src.to(DEVICE)

                    with torch.no_grad():
                        if demo_task in ("machine_translation", "summarization"):
                            gen = model.greedy_decode(src, sos_idx=SOS_IDX, eos_idx=EOS_IDX)
                            tgt_v = vocabs[1] if isinstance(vocabs, tuple) else vocabs
                            output_text = " ".join(tgt_v.decode(gen[0].tolist()))
                            st.markdown("### 📤 Output")
                            st.success(output_text)

                        elif demo_task == "sentiment":
                            logits = model(src)
                            probs  = torch.softmax(logits, dim=-1)[0]
                            pred   = logits.argmax(-1).item()
                            label  = "😊 Positive" if pred == 1 else "😞 Negative"
                            conf   = probs[pred].item()
                            st.markdown("### 📤 Prediction")
                            st.success(f"**{label}** (confidence: {conf:.1%})")
                            fig = px.bar(
                                x=["Negative", "Positive"],
                                y=probs.cpu().numpy(),
                                labels={"x": "Sentiment", "y": "Probability"},
                                template="plotly_dark", height=300,
                            )
                            st.plotly_chart(fig, use_container_width=True)

                        elif demo_task == "ner":
                            outputs = model(src)
                            preds   = outputs.argmax(-1)[0].cpu().tolist()
                            # Align with tokens (skip SOS/EOS)
                            aligned = preds[1:len(tokens)+1]
                            rows = [{"Token": t, "Tag": NER_LABEL_NAMES[min(p, NUM_NER-1)]}
                                    for t, p in zip(tokens, aligned)]
                            st.markdown("### 📤 Token Tags")
                            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                except Exception as e:
                    st.error(f"Inference error: {e}")
                    import traceback
                    st.code(traceback.format_exc())


# ══════════════════════════════════════════════════════════════════════════════
# ASSIGNMENT REPORT PAGE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📄 Assignment Report":
    st.markdown("<div class='main-header'><h1>📄 Assignment Report</h1></div>", unsafe_allow_html=True)
    doc_path = os.path.join("docs", "assignment_report.md")
    if os.path.exists(doc_path):
        with open(doc_path, encoding="utf-8") as f:
            content = f.read()
        st.markdown(content)
    else:
        st.info("Assignment report not found. Generating placeholder…")
        st.markdown("""
## Assignment Report: Transformer-based NLP Comparative Study

**Project Overview** — This assignment presents a comparative study of four neural sequence
models—Transformer, Seq2Seq, LSTM, and GRU—across four NLP tasks: machine translation,
text summarization, sentiment classification, and named entity recognition. All models were
implemented from scratch and trained on identical data splits using a shared preprocessing
pipeline to ensure fair comparison. This project demonstrates how the modern Transformer compares
to basic recurrent baselines (implemented without attention architectures).

*(Full document available in `docs/assignment_report.md` after running the project.)*
        """)
