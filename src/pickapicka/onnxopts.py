"""The options every ONNX Runtime session in the app is made with.

Arm KleidiAI off. onnxruntime 1.25's Arm build sends convolutions through
KleidiAI's kernels (`ArmKleidiAI::MlasConv`), and on Apple silicon those keep
memory on every thread that runs a model and never give it back. The server's
worker threads live for the whole session, so each photo the viewer rendered
with a face or segmentation model added about 15 MB that stayed: the app grew
past 4 GB within a day, went to swap, and slowed until the next photo would
not load. Measured on 120 viewer renders on long-lived threads, the footprint
went 2.0, 2.4, 3.0, 3.4 GB with KleidiAI and 1.6, 1.7, 1.9, 1.6 GB without it,
in the same time (65 s and 67 s): the models here are small enough that
MLAS's own kernels are as quick.

`mlas.disable_kleidiai` is a session config key; it is read per session, so
every session needs it, including the ones insightface makes for itself.
"""
from __future__ import annotations

from typing import Any

PROVIDERS = ["CPUExecutionProvider"]
# Apple silicon's GPU, for a model big enough to be worth it. MLProgram and not
# the default NeuralNetwork format, which computes in 16-bit floats there; and
# not the Neural Engine, which only has those.
GPU_PROVIDERS = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
                 *PROVIDERS]
DISABLE_KLEIDIAI = "mlas.disable_kleidiai"


def session_options(log_severity: int | None = None, threads: int | None = None) -> Any:
    """`threads` for a small model run on several pictures at a time, each on its
    own; left out, a run spreads over the machine's cores."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads is not None:
        so.intra_op_num_threads = threads
    so.add_session_config_entry(DISABLE_KLEIDIAI, "1")
    if log_severity is not None:
        so.log_severity_level = log_severity
    return so


def session(model_path: str, log_severity: int | None = None, gpu: bool = False,
            threads: int | None = None) -> Any:
    import onnxruntime as ort
    return ort.InferenceSession(model_path, session_options(log_severity, threads),
                                providers=GPU_PROVIDERS if gpu else PROVIDERS)


def face_analysis(allowed_modules: list[str]) -> Any:
    """insightface's FaceAnalysis, its models' sessions made with
    `session_options`. FaceAnalysis hands onnxruntime its providers and nothing
    else, so each model gets a new session on the same file before `prepare`;
    the graph is the same, so the names and shapes each model read from the
    first one still hold, and no model has run on the first one yet."""
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(allowed_modules=allowed_modules, providers=PROVIDERS)
    for model in app.models.values():
        model.session = session(model.model_file)
    return app
