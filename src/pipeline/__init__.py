"""Classical DIP pipeline: one module per step + the end-to-end runner.

    thresholding.py           Step 1a: global Otsu (written from scratch)
    adaptive_thresholding.py  Step 1b: adaptive (block-wise) Otsu -> binary used by the pipeline
    skew_correction.py        Step 2: projection-profile deskew (binary in -> binary out)
    line_segmentation.py      Step 3: row profile + gap-tolerant scan -> line crops
    pipeline.py               end-to-end: image path -> all steps (python -m src.pipeline.pipeline <image>)

No imports here on purpose: importing one step module (e.g. from a notebook) must not
load pipeline.py, which pulls in torch and the recognition model (src/model/).
"""
