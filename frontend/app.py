import json
from importlib.metadata import PackageNotFoundError, version
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# MediaPipe must load before Pandas in this Windows environment.
from backend.predictors import AmritaVideoPredictor, CSLRTVideoPredictor
from backend.dataset_registry import get_dataset_status
from backend.text_to_sign import TextToSignLookup
from frontend.components import apply_styles, feature_card, page_heading

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="SIGNBRIDGE | ISL Research",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles()

PAGES = (
    "Home dashboard",
    "ISL to English",
    "English to ISL",
    "Model performance",
    "About and research",
    "System architecture",
)


@st.cache_data(show_spinner=False)
def dataset_status():
    return get_dataset_status()


@st.cache_resource(show_spinner=False)
def text_lookup():
    return TextToSignLookup()


@st.cache_resource(show_spinner=False)
def amrita_predictor():
    return AmritaVideoPredictor()


@st.cache_resource(show_spinner=False)
def cslrt_predictor():
    return CSLRTVideoPredictor()


with st.sidebar:
    st.markdown(
        '<div class="sb-eyebrow">Research platform</div>'
        '<h2 style="margin:.1rem 0 .2rem">SIGNBRIDGE</h2>'
        '<p style="font-size:.84rem;color:#9fb3bd">Bidirectional Indian Sign Language Translation</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="sb-rule">', unsafe_allow_html=True)
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    st.markdown('<hr class="sb-rule">', unsafe_allow_html=True)
    st.caption("Local research prototype · CPU compatible")
    st.caption("ISL datasets remain separate by task.")


def render_home():
    status = dataset_status()
    page_heading(
        "SIGN LANGUAGE · RESEARCH · ACCESSIBILITY",
        "SIGNBRIDGE",
        "A multimodal research framework for bidirectional Indian Sign Language translation.",
    )
    st.markdown(
        """
        <div class="sb-hero">
          <div class="sb-eyebrow">Research framework</div>
          <h2 style="font-size:clamp(1.4rem,3vw,2.1rem);margin:.1rem 0 .65rem">
            From visual language to meaningful connection.
          </h2>
          <p class="sb-subtitle" style="margin:0">
            Explore two distinct directions: isolated and sentence-level sign
            recognition, plus exact English phrase retrieval from existing ISL
            annotations. Each dataset and task is evaluated independently.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")
    left, right = st.columns(2, gap="medium")
    with left:
        feature_card(
            "◉",
            "ISL to English",
            "Analyze a sign video using a task-specific model, review its label "
            "and uncalibrated model score, and inspect low landmark coverage.",
        )
    with right:
        feature_card(
            "↔",
            "English to ISL",
            "Retrieve exact annotated English phrases, their corpus glosses, "
            "and local example clips without inventing ISL grammar.",
        )

    st.markdown("### Verified dataset snapshot")
    columns = st.columns(4)
    cards = (
        ("Amrita videos", status["amrita"].valid_rows),
        ("Amrita isolated classes", status["amrita"].class_count),
        ("ISL-CSLRT valid annotations", status["isl_cslrt"].valid_rows),
        ("ISL-CSLRT sentence classes", status["isl_cslrt"].class_count),
    )
    for column, (label, value) in zip(columns, cards):
        column.metric(label, f"{value:,}")

    st.markdown("### Two tasks, two data paths")
    a, b = st.columns(2)
    with a:
        st.markdown(
            '<div class="sb-card"><div class="sb-eyebrow">01 · Isolated signs</div>'
            '<h3>Amrita SLR</h3><p>Video → landmarks → isolated sign class → English label. '
            'Signer-independent evaluation is not currently verified.</p></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="sb-card"><div class="sb-eyebrow">02 · Sentence research</div>'
            '<h3>ISL-CSLRT</h3><p>Continuous video → temporal landmarks → sentence-class '
            'prediction and corpus gloss research. This baseline is not unrestricted translation.</p></div>',
            unsafe_allow_html=True,
        )
    st.markdown("")
    st.info(
        "Research transparency: previous ISL-CSLRT BiLSTM test accuracy is 3.06%; "
        "feature ablations reported 1.02%. These are existing results, not Amrita SLR metrics."
    )


def render_isl_to_english():
    page_heading(
        "VIDEO RECOGNITION",
        "ISL to English",
        "Choose the task that matches the dataset. Amrita SLR supports isolated signs; "
        "ISL-CSLRT is a low-performing sentence-classification research baseline.",
    )
    task = st.selectbox(
        "Recognition task",
        ("Amrita SLR · isolated sign", "ISL-CSLRT · sentence classification"),
    )
    st.info(
        "These are closed-set research classifiers. A sign outside the training "
        "classes may still receive a known-class prediction; softmax scores are "
        "uncalibrated and cannot prove that a sign is supported."
    )
    uploaded = st.file_uploader(
        "Upload a sign video",
        type=("mp4", "mov", "avi", "mkv"),
        help="Processing is performed locally; videos are not copied into the dataset.",
    )
    if uploaded is None:
        st.markdown(
            '<div class="sb-note">Webcam video capture is not enabled in this build. '
            'A single webcam still image cannot supply the temporal sequence required by these models.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.video(uploaded)
        if st.button("Analyze video", type="primary", use_container_width=True):
            predictor_factory = (
                amrita_predictor
                if task.startswith("Amrita")
                else cslrt_predictor
            )
            suffix = Path(uploaded.name).suffix or ".mp4"
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    prefix="signbridge_", suffix=suffix, delete=False
                ) as temp_file:
                    temp_file.write(uploaded.getbuffer())
                    temp_path = Path(temp_file.name)

                with st.spinner("Sampling frames and extracting pose/hand landmarks..."):
                    result = predictor_factory().predict(temp_path)
                st.session_state["latest_prediction"] = {
                    "task": task,
                    "label": result.label,
                    "score": result.score,
                    "detected_frame_ratio": result.detected_frame_ratio,
                    "inference_seconds": result.inference_seconds,
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                history = st.session_state.setdefault("recognition_history", [])
                history.insert(0, st.session_state["latest_prediction"])
                del history[10:]
            except FileNotFoundError as error:
                st.warning(str(error))
            except (ValueError, RuntimeError) as error:
                st.error(f"Video analysis could not be completed: {error}")
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    prediction = st.session_state.get("latest_prediction")
    if prediction:
        st.markdown("### Latest result")
        st.success(f"Prediction: **{prediction['label']}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Top-class softmax score", f"{prediction['score']:.1%}")
        c2.metric("Frames with detected landmarks", f"{prediction['detected_frame_ratio']:.1%}")
        c3.metric("Inference time", f"{prediction['inference_seconds']:.2f} s")
        st.caption(
            f"{prediction['task']} · {prediction['time']}. "
            "The softmax score is not calibrated confidence; treat the result as a research suggestion."
        )
        if prediction["detected_frame_ratio"] == 0:
            st.error("No pose or hand landmarks were detected; this prediction is not reliable.")
        if prediction["task"].startswith("ISL-CSLRT"):
            st.warning(
                "Sentence-classification baseline only. Existing held-out test accuracy is 3.06%; "
                "this output is not unrestricted continuous translation."
            )

    history = st.session_state.get("recognition_history", [])
    if history:
        st.markdown("### Recent recognition history")
        st.dataframe(
            pd.DataFrame(history)[
                ["time", "task", "label", "score", "detected_frame_ratio"]
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_english_to_isl():
    page_heading(
        "ANNOTATION-BASED RETRIEVAL",
        "English to ISL",
        "Search exact English phrases present in the existing ISL-CSLRT annotations. "
        "This is corpus retrieval, not unrestricted or interpreter-validated translation.",
    )
    with st.form("english_to_isl_form"):
        english_text = st.text_input(
            "English sentence",
            placeholder="For example: are you free today",
        )
        submitted = st.form_submit_button("Find annotated ISL examples", type="primary")
    if submitted:
        try:
            result = text_lookup().lookup(english_text)
            st.session_state["text_lookup_result"] = result
            st.session_state["sign_clip_index"] = 0
        except (FileNotFoundError, pd.errors.ParserError) as error:
            st.error(f"Could not load corpus annotations: {error}")
            return

    result = st.session_state.get("text_lookup_result")
    if not result:
        return
    if not result.supported:
        st.warning(result.message)
        return
    st.success(result.message)
    st.markdown("### Corpus gloss")
    st.code("  →  ".join(result.gloss_sequence), language=None)
    if not result.video_paths:
        st.info("The phrase annotation exists, but no matching local video file was resolved.")
        return

    st.markdown(f"### Sign video examples · {len(result.video_paths)} available")
    paths = result.video_paths
    current = min(
        int(st.session_state.get("sign_clip_index", 0)),
        len(paths) - 1,
    )
    st.session_state["sign_clip_index"] = current
    previous, replay, next_clip = st.columns([1, 1, 1])
    with previous:
        if st.button("← Previous", disabled=current == 0):
            st.session_state["sign_clip_index"] = current - 1
            st.rerun()
    with replay:
        st.caption(f"Clip {current + 1} of {len(paths)}")
    with next_clip:
        if st.button("Next →", disabled=current >= len(paths) - 1):
            st.session_state["sign_clip_index"] = current + 1
            st.rerun()
    clip_path = PROJECT_ROOT / paths[current]
    st.caption(paths[current].as_posix())
    st.video(str(clip_path))
    st.caption("Use the player replay control to replay this example.")


def _read_csv(path: Path):
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _show_confusion_matrix(matrix: pd.DataFrame, title: str) -> None:
    if matrix.empty or matrix.shape[1] < 2:
        st.info(f"{title} is empty.")
        return
    labels = matrix.iloc[:, 0].astype(str).to_numpy()
    values = matrix.iloc[:, 1:].to_numpy()
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(values, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    step = max(1, len(labels) // 20)
    ticks = list(range(0, len(labels), step))
    axis.set_xticks(ticks, labels[ticks], rotation=80, ha="right", fontsize=7)
    axis.set_yticks(ticks, labels[ticks], fontsize=7)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(title)
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def render_performance():
    page_heading(
        "EVALUATION · REAL SAVED METRICS",
        "Model performance",
        "Results are separated by dataset and task. Values are read from saved experiment reports.",
    )
    st.markdown("### Amrita SLR · isolated sign recognition")
    pointer_path = PROJECT_ROOT / "models" / "saved_models" / "amrita_isolated_latest.json"
    if pointer_path.is_file():
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        result_dir = PROJECT_ROOT / pointer["results"]
        metrics_path = result_dir / "metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            cols = st.columns(5)
            for col, key, label in (
                (cols[0], "training_accuracy_at_selected_epoch", "Train accuracy"),
                (cols[1], "validation_accuracy", "Validation accuracy"),
                (cols[2], "test_accuracy", "Test accuracy"),
                (cols[3], "test_macro_f1", "Test macro F1"),
                (cols[4], "model_forward_seconds_per_video", "Model forward/video"),
            ):
                col.metric(label, f"{metrics[key]:.3f} s" if "seconds" in key else f"{metrics[key]:.1%}")
            st.caption(
                f"Selected model: {metrics['model']} · {metrics['test_samples']} test videos · "
                "class-stratified video split; signer-independent evaluation not verified."
            )
            comparison = _read_csv(result_dir / "validation_model_comparison.csv")
            if comparison is not None:
                st.markdown("#### Architecture comparison (validation only)")
                st.dataframe(comparison, use_container_width=True, hide_index=True)
            history_candidates = list(result_dir.glob("*_history.csv"))
            selected_history = next(
                (
                    file
                    for file in history_candidates
                    if file.stem.startswith(metrics["model"].lower().replace(" ", "_"))
                ),
                None,
            )
            if selected_history:
                history = pd.read_csv(selected_history).set_index("epoch")
                st.markdown("#### Selected model training curves")
                st.line_chart(
                    history[["train_loss", "validation_loss"]],
                    color=["#35d0bd", "#70a7ff"],
                )
                st.line_chart(
                    history[["train_accuracy", "validation_accuracy"]],
                    color=["#35d0bd", "#70a7ff"],
                )
            report = _read_csv(result_dir / "test_classification_report.csv")
            if report is not None:
                st.markdown("#### Class-wise held-out test report")
                st.dataframe(report, use_container_width=True, height=350)
            confusion = _read_csv(result_dir / "test_confusion_matrix.csv")
            if confusion is not None:
                st.markdown("#### Held-out test confusion matrix")
                _show_confusion_matrix(confusion, "Amrita SLR · held-out test")
                with st.expander("Confusion matrix values"):
                    st.dataframe(confusion, use_container_width=True, height=350)
        else:
            st.warning("The registered Amrita results file is missing.")
    else:
        st.info(
            "No Amrita isolated-sign training run is registered yet. "
            "The existing ISL-CSLRT checkpoint must not be used for Amrita labels."
        )

    st.markdown("### ISL-CSLRT · sentence classification")
    summary_path = PROJECT_ROOT / "results" / "bilstm" / "bilstm_diagnostic_summary.csv"
    summary = _read_csv(summary_path)
    if summary is not None:
        metric_map = {
            str(row["Metric"]).strip().lower(): row["Value"]
            for _, row in summary.iterrows()
        }
        accuracy = float(metric_map.get("test accuracy", float("nan")))
        history = _read_csv(
            PROJECT_ROOT / "results" / "bilstm" / "training_history.csv"
        )
        report = _read_csv(
            PROJECT_ROOT / "results" / "bilstm" / "classification_report.csv"
        )
        selected_history = None
        if history is not None and "Validation_Loss" in history:
            selected_history = history.loc[history["Validation_Loss"].idxmin()]
        macro = None
        if report is not None and "precision" in report.columns:
            report_index = report.columns[0]
            report = report.set_index(report_index)
            if "macro avg" in report.index:
                macro = report.loc["macro avg"]
            st.markdown("#### Class-wise held-out test report")
            st.dataframe(report, use_container_width=True, height=350)
        cols = st.columns(6)
        cols[0].metric("Train accuracy at best-val-loss epoch", f"{selected_history['Train_Accuracy']:.2%}" if selected_history is not None else "Not recorded")
        cols[1].metric("Validation accuracy", f"{selected_history['Validation_Accuracy']:.2%}" if selected_history is not None else "Not recorded")
        cols[2].metric("Test accuracy", f"{accuracy:.2%}")
        cols[3].metric("Test macro precision", f"{float(macro['precision']):.2%}" if macro is not None else "Not recorded")
        cols[4].metric("Test macro recall", f"{float(macro['recall']):.2%}" if macro is not None else "Not recorded")
        cols[5].metric("Test macro F1", f"{float(macro['f1-score']):.2%}" if macro is not None else "Not recorded")
        cols = st.columns(2)
        cols[0].metric(
            "Correct / test samples",
            f"{int(metric_map.get('test correct predictions', 0))} / {int(metric_map.get('test total predictions', 0))}",
        )
        cols[1].metric(
            "Classes with zero recall",
            f"{int(metric_map.get('classes with zero recall', 0))}",
        )
    feature_summary = _read_csv(
        PROJECT_ROOT / "results" / "feature_ablation" / "feature_ablation_summary.csv"
    )
    if feature_summary is not None:
        st.markdown("#### Existing feature ablations")
        st.dataframe(feature_summary, use_container_width=True, hide_index=True)
    cslrt_history = _read_csv(PROJECT_ROOT / "results" / "bilstm" / "training_history.csv")
    if cslrt_history is not None and {
        "Train_Loss",
        "Validation_Loss",
    }.issubset(cslrt_history.columns):
        chart = cslrt_history.rename(
            columns={
                "Epoch": "epoch",
                "Train_Loss": "train_loss",
                "Validation_Loss": "validation_loss",
                "Train_Accuracy": "train_accuracy",
                "Validation_Accuracy": "validation_accuracy",
            }
        ).set_index("epoch")
        st.markdown("#### Existing BiLSTM training history")
        st.line_chart(
            chart[["train_loss", "validation_loss"]],
            color=["#35d0bd", "#70a7ff"],
        )
        if {"train_accuracy", "validation_accuracy"}.issubset(chart.columns):
            st.line_chart(
                chart[["train_accuracy", "validation_accuracy"]],
                color=["#35d0bd", "#70a7ff"],
            )
    confusion_path = PROJECT_ROOT / "results" / "bilstm" / "confusion_matrix.csv"
    confusion = _read_csv(confusion_path)
    if confusion is not None:
        st.markdown("#### Existing ISL-CSLRT test confusion matrix")
        _show_confusion_matrix(confusion, "ISL-CSLRT · held-out test")
        with st.expander("Confusion matrix values"):
            st.dataframe(confusion, use_container_width=True, height=350)
    st.warning(
        "The ISL-CSLRT split is class-aware, not signer-disjoint. "
        "Its 3.06% test accuracy and the 1.02% ablation results are retained unchanged."
    )


def render_research():
    page_heading(
        "PROJECT CONTEXT",
        "About and research",
        "Research goals, dataset boundaries, methodology, and the limitations that shape interpretation.",
    )
    st.markdown("### Problem and motivation")
    st.write(
        "Communication barriers remain for Deaf and hearing communities when "
        "sign-language interpretation is unavailable. SIGNBRIDGE investigates "
        "computer-vision methods for ISL video understanding and retrieval-based "
        "text-to-sign examples."
    )
    st.markdown("### Research objectives")
    st.markdown(
        "- Train and evaluate isolated sign recognition using Amrita SLR.\n"
        "- Investigate sentence-level recognition and gloss prediction using ISL-CSLRT.\n"
        "- Preserve exact corpus phrase-to-gloss/video retrieval for supported text.\n"
        "- Report reproducible metrics, limitations, and dataset provenance."
    )
    st.markdown("### Dataset roles")
    st.markdown(
        "**Amrita SLR:** 978 annotated videos, 49 isolated sign classes. "
        "Used only for isolated sign recognition.\n\n"
        "**ISL-CSLRT:** 492 valid annotated records, 101 English sentence classes. "
        "Used only for sentence-level research and corpus retrieval."
    )
    st.markdown("### Methodology")
    st.write(
        "Videos are sampled at a fixed temporal rate, letterboxed to a common "
        "256×256 frame, and processed with MediaPipe Holistic. Pose is normalized "
        "relative to shoulder midpoint and shoulder width; each hand is represented "
        "relative to its wrist. Missing detections are zero-filled and accompanied "
        "by explicit detection indicators. Sequences are resampled to 32 timesteps."
    )
    st.markdown("### Limitations")
    st.markdown(
        "- Existing ISL-CSLRT results show poor generalisation and few examples per class.\n"
        "- The split does not establish signer independence; metadata says `NOT_VERIFIED`.\n"
        "- Amrita filenames include possible signer candidates, but they are not treated as verified identities.\n"
        "- Softmax scores are not calibrated confidence estimates.\n"
        "- Exact phrase retrieval is not a general English-to-ISL grammar model and is not claimed interpreter-validated."
    )
    st.markdown("### Future work")
    st.write(
        "Improve signer-verified evaluation, expand the Amrita validation protocol, "
        "evaluate facial/non-manual features, build gloss-sequence metrics, and "
        "conduct interpreter review of mappings before making linguistic claims."
    )
    with st.expander("Runtime diagnostics"):
        st.code(f"Interpreter: {sys.executable}")
        for package in ("numpy", "pyarrow", "pandas", "streamlit", "mediapipe", "torch"):
            try:
                installed = version(package)
            except PackageNotFoundError:
                installed = "not installed"
            st.write(f"{package}: {installed}")


def render_architecture():
    page_heading(
        "SEPARATE DATA PATHS",
        "System architecture",
        "The two video datasets support different learning tasks; text retrieval is a third, annotation-driven path.",
    )
    graph = r"""
    digraph SIGNBRIDGE {
      graph [bgcolor="transparent", rankdir=LR, pad="0.25", nodesep="0.45", ranksep="0.65"];
      node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11, color="#286171", fontcolor="#e8f0f3", fillcolor="#102b37", margin="0.18,0.12"];
      edge [color="#35d0bd", penwidth=1.5, arrowsize=0.7];
      A0 [label="Amrita SLR\nisolated videos", fillcolor="#133b3e"];
      A1 [label="Frame sampling\n+ MediaPipe landmarks"];
      A2 [label="Isolated sign\nclassifier"];
      A3 [label="English sign label", fillcolor="#153b43"];
      A0 -> A1 -> A2 -> A3;
      C0 [label="ISL-CSLRT\nsentence videos", fillcolor="#183451"];
      C1 [label="Frame sampling\n+ MediaPipe landmarks"];
      C2 [label="Sentence-level\nclassification research"];
      C3 [label="English sentence /\ngloss class", fillcolor="#1a3b54"];
      C0 -> C1 -> C2 -> C3;
      T0 [label="English text", fillcolor="#133b3e"];
      T1 [label="Exact annotation\nlookup"];
      T2 [label="Corpus gloss\nsequence"];
      T3 [label="Matching local\nISL video clips", fillcolor="#153b43"];
      T0 -> T1 -> T2 -> T3;
      {rank=same; A0; C0; T0}
      {rank=same; A3; C3; T3}
    }
    """
    st.graphviz_chart(graph, use_container_width=True)
    st.markdown(
        '<div class="sb-note">No Amrita labels are used to train the ISL-CSLRT model, '
        'and no ISL-CSLRT labels are used for Amrita isolated recognition.</div>',
        unsafe_allow_html=True,
    )


if page == "Home dashboard":
    render_home()
elif page == "ISL to English":
    render_isl_to_english()
elif page == "English to ISL":
    render_english_to_isl()
elif page == "Model performance":
    render_performance()
elif page == "About and research":
    render_research()
else:
    render_architecture()
