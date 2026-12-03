r"""Streamlit app: image of handwritten math -> LaTeX, showing the output of every step.

Run from the project root (conda env dip_project):
    streamlit run app.py

The app only calls `run_pipeline` from src/pipeline/pipeline.py and displays the
dict it returns. No step is computed here, so the app always shows exactly what
the pipeline does. Nothing is written to disk (run_pipeline(..., save=False));
the final .tex and the line-box image can be downloaded instead.
When a new step is added to run_pipeline, add a section for its outputs below.
"""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from matplotlib.figure import Figure   # Figure, not pyplot: safe in Streamlit's script thread

from src.pipeline.pipeline import DEFAULT_WEIGHTS, ROOT, run_pipeline

IMAGE_TYPES = ["png", "jpg", "jpeg"]
WEIGHTS = Path(DEFAULT_WEIGHTS)
# weights path as shown on the page: relative to the project root when it is inside it
WEIGHTS_LABEL = WEIGHTS.relative_to(ROOT) if WEIGHTS.is_relative_to(ROOT) else WEIGHTS


# ---- Run the pipeline (once per uploaded file) --------------------------------
@st.cache_data(show_spinner=False, max_entries=5)
def process(image_bytes, file_name):
    """Uploaded file -> (results dict from run_pipeline, seconds it took).

    run_pipeline takes a file path, so the upload is written under its own name
    to a temporary folder that is deleted right after. Streamlit re-runs this
    whole script on every click; the cache returns the stored result for the
    same file, so the pipeline (and the model) runs only once per image.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file_name).name
        path.write_bytes(image_bytes)
        start = time.perf_counter()
        results = run_pipeline(path, save=False)
        seconds = time.perf_counter() - start
    return results, seconds


# ---- Small display helpers (display only, no pipeline logic) -------------------
def num(value):
    """Short text for a number: 6.0 -> '6', 3.14159 -> '3.14'."""
    return f"{float(value):.3g}"


def png_bytes(image):
    """Image array -> PNG file bytes (for a download button)."""
    ok, buf = cv2.imencode(".png", image)
    return buf.tobytes() if ok else b""


def show_latex(latex):
    """Rendered formula + the raw LaTeX (the model's output is not always valid LaTeX)."""
    if not latex.strip():
        st.caption("(empty prediction)")
        return
    st.latex(latex)
    st.code(latex, language="latex")


def skew_figure(info):
    """Step 2 search curve S(θ), divided by the median of the coarse curve.

    Divided this way the height of the peak is r, the number the pipeline
    compares with R_MIN to decide whether to rotate at all.
    """
    median = float(np.median(info["scores"])) or 1.0      # 0 when the image has no ink
    wrap = lambda a: (np.asarray(a) + 90.0) % 180.0 - 90.0  # fine angles may pass ±90°

    fig = Figure(figsize=(8, 3), layout="constrained")
    ax = fig.subplots()
    ax.plot(info["angles"], info["scores"] / median, color="0.45", lw=1, label="coarse search (1°)")
    if len(info["fine_angles"]):
        ax.plot(wrap(info["fine_angles"]), info["fine_scores"] / median, ".",
                color="tab:orange", ms=4, label="fine search (0.1°)")
    ax.axvline(info["theta_raw"], color="tab:red", ls="--", lw=1,
               label=f"best angle θ* = {info['theta_raw']:.1f}°")
    ax.set_xlim(-90, 90)
    ax.set_xlabel("angle θ (degrees)")
    ax.set_ylabel("S(θ) / median S")
    ax.legend(loc="upper right", fontsize=8)
    return fig


def lines_figure(boxes_bgr, info, lines):
    """Step 3: line boxes on the deskewed binary | row profile p(y), on the same rows."""
    h, w = boxes_bgr.shape[:2]
    fig_h = min(max(9 * h / w, 3), 14)                   # roughly the image's shape, capped
    fig = Figure(figsize=(12, fig_h), layout="constrained")
    ax_img, ax_p = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [3, 1]})

    ax_img.imshow(boxes_bgr[..., ::-1], aspect="auto", interpolation="nearest")  # BGR -> RGB
    ax_img.set_title("deskewed binary with line boxes (red) and line numbers")
    ax_img.axis("off")

    ax_p.plot(info["profile"], np.arange(len(info["profile"])), color="0.3", lw=0.8)
    for start, end in lines:
        ax_p.axhspan(start, end, color="tab:green", alpha=0.2)
    ax_p.axvline(info["ink_min"], color="tab:red", ls="--", lw=0.8,
                 label=f"ink row if p(y) ≥ {info['ink_min']}")
    ax_p.set_ylim(h, 0)
    ax_p.set_title("row profile p(y)")
    ax_p.set_xlabel("ink pixels in the row")
    ax_p.legend(loc="lower right", fontsize=8)
    return fig


# ---- Page sections ----------------------------------------------------------------
def show_summary(results, image_bytes, file_name, seconds):
    """Input image next to the final LaTeX, with download buttons."""
    stem = Path(file_name).stem
    col_in, col_out = st.columns(2, gap="large")
    with col_in:
        st.subheader("Input")
        st.image(image_bytes, caption=file_name, width="stretch")
    with col_out:
        st.subheader("Recognised LaTeX")
        n = len(results["step3_lines"])
        st.caption(f"{n} line{'s' if n != 1 else ''} found · pipeline took {seconds:.1f} s")
        if results["step4_latex"]:
            show_latex(results["step4_latex"])
        else:
            st.warning("No text lines were found, so there is nothing to recognise.")
        # Same file names run_pipeline uses when it saves (here nothing is saved).
        st.download_button("Download .tex", results["step4_latex"].encode("utf-8"),
                           file_name=f"Output_{stem}.tex", mime="text/plain",
                           on_click="ignore", disabled=not results["step4_latex"])
        st.download_button("Download line-box image",
                           png_bytes(results["step3_line_boxes"]),
                           file_name=f"Output_{stem}_step3_line_boxes.png",
                           mime="image/png", on_click="ignore")


def show_step1(results, image_bytes):
    p = results["step1_params"]
    st.markdown("**Adaptive (block-wise) Otsu.** The image is turned to grayscale, "
                "resized to height 1000 px and lightly blurred. Otsu's threshold is found in "
                "overlapping blocks and interpolated to every pixel. Block size and contrast "
                "gate C are estimated for this image. Ink = white.")
    m = st.columns(4)
    m[0].metric("Stroke width w", f"{num(results['stroke_width'])} px",
                help="Median ink-run length; reused by Step 3")
    m[1].metric("Noise σₙ", num(p["sigma_n"]))
    m[2].metric("Block size", f"{p['block']} px", help="odd(8·w)")
    m[3].metric("Contrast gate C", num(p["C"]), help="4·σₙ")
    col_a, col_b = st.columns(2)
    col_a.image(image_bytes, caption="input", width="stretch")
    col_b.image(results["step1_binary"], caption="step1_binary (ink = 255)", width="stretch")


def show_step2(results):
    info = results["step2_info"]
    st.markdown("**Projection-profile deskew.** The binary is rotated over −90°…90° and the "
                "angle whose row profile is most peaked (largest S(θ) = Σ p²) wins. The same "
                "binary is then rotated with nearest-neighbour, so it stays black and white.")
    m = st.columns(4)
    m[0].metric("Rotation applied θ", f"{info['theta']:.1f}°")
    m[1].metric("Best angle θ*", f"{info['theta_raw']:.1f}°")
    m[2].metric("Peak sharpness r", f"{info['r']:.2f}", help="S(θ*) / median S")
    m[3].metric("Fallback to 0°", "yes" if info["fallback"] else "no",
                help="yes = no clear peak (r too small), so the image is not rotated")
    st.pyplot(skew_figure(info), width="stretch")
    col_a, col_b = st.columns(2)
    col_a.image(results["step1_binary"], caption="before: step1_binary", width="stretch")
    col_b.image(results["step2_binary"], caption=f"after: step2_binary (rotated {info['theta']:.1f}°)",
                width="stretch")


def show_step3(results):
    info = results["step3_info"]
    lines = results["step3_lines"]
    st.markdown("**Row projection profile.** p(y) = number of ink pixels in row y. A line "
                "continues across empty gaps of at most G_max rows (so fraction bars stay "
                "with their numerator and denominator); lines shorter than H_min are dropped. "
                "Both are multiples of the Step-1 stroke width.")
    m = st.columns(4)
    m[0].metric("Lines found", len(lines))
    m[1].metric("Stroke width w", f"{num(info['stroke_w'])} px")
    m[2].metric("Max gap G_max", f"{info['gap_max']} px", help="≈ 3·w")
    m[3].metric("Min height H_min", f"{info['min_h']} px", help="≈ 3·w")
    st.pyplot(lines_figure(results["step3_line_boxes"], info, lines), width="stretch")
    if not lines:
        st.info("No lines found.")
    for item in results["step3_line_crops"]:
        y0, y1, x0, x1 = item["box"]
        st.image(item["crop"], width="content",
                 caption=f"line {item['index']}: rows {y0}–{y1}, columns {x0}–{x1}")


def show_step4(results):
    st.markdown("**Recognition model** (CNN + row/column BiLSTM + attention decoder, "
                f"weights `{WEIGHTS_LABEL}`). "
                "Each line crop is read on its own; the lines are then joined top to bottom "
                r"with `\\` inside `\begin{gathered} … \end{gathered}`.")
    if not results["step3_line_crops"]:
        st.info("No lines, so the model had nothing to read.")
        return
    for item in results["step3_line_crops"]:
        st.markdown(f"**Line {item['index']}**")
        col_a, col_b = st.columns([1, 2], gap="large")
        col_a.image(item["crop"], width="stretch")
        with col_b:
            show_latex(item["latex"])
        st.divider()
    st.markdown("**All lines together** (`step4_latex`)")
    show_latex(results["step4_latex"])


def show_results(results, image_bytes, file_name, seconds):
    """Whole results page for one image."""
    show_summary(results, image_bytes, file_name, seconds)
    st.header("Step by step")
    tabs = st.tabs(["1 · Thresholding", "2 · Skew correction",
                    "3 · Line segmentation", "4 · Recognition"])
    with tabs[0]:
        show_step1(results, image_bytes)
    with tabs[1]:
        show_step2(results)
    with tabs[2]:
        show_step3(results)
    with tabs[3]:
        show_step4(results)


def main():
    st.set_page_config(page_title="Handwritten math to LaTeX", layout="wide")
    st.title("Handwritten math → LaTeX")
    st.caption("Classical DIP pipeline (`src/pipeline/pipeline.py`): thresholding → skew "
               "correction → line segmentation → recognition model, one line at a time.")

    with st.sidebar:
        st.header("About")
        st.markdown("Upload a photo or scan of handwritten math. The app runs "
                    "`run_pipeline` on it and shows the output of every step.\n\n"
                    "Nothing is saved to disk; use the download buttons to keep the results.")
        st.caption(f"Model weights: `{WEIGHTS_LABEL}`")

    if not WEIGHTS.is_file():
        st.error(f"Model weights not found: `{WEIGHTS}`. Step 4 needs the trained model.")
        st.stop()

    uploaded = st.file_uploader("Image of handwritten math", type=IMAGE_TYPES)
    if uploaded is None:
        st.info("Upload a PNG or JPG image to start.")
        st.stop()

    image_bytes = uploaded.getvalue()
    try:
        with st.spinner("Running the pipeline… (the first image also loads the model)"):
            results, seconds = process(image_bytes, uploaded.name)
    except Exception as err:                       # e.g. a file OpenCV cannot read
        st.error(f"The pipeline failed on this image: {err}")
        st.stop()

    show_results(results, image_bytes, uploaded.name, seconds)


if __name__ == "__main__":          # `streamlit run app.py` runs the file as __main__
    main()
