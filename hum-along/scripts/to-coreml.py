"""Convert homr's ONNX models to Core ML (.mlpackage) for the iPhone, and check each against ONNX Runtime.

ONNX -> PyTorch (onnx2torch) -> Core ML (coremltools), fp16 weights.
Run: tools/omr/coreml-venv/bin/python -I scripts/to-coreml.py segnet [encoder] [decoder]
Reads tools/omr/models/<name>.onnx (scripts/fetch-models.sh), writes App/Models/<name>.mlpackage.
"""
import sys, time
import numpy as np, onnx, onnxruntime as ort, torch, coremltools as ct
from onnx import numpy_helper, TensorProto
from onnx2torch import convert

SRC = "tools/omr/models"   # ONNX, from scripts/fetch-models.sh
MODELS = "App/Models"      # Core ML, bundled in the app

def report(name, ref, got):
    ref, got = np.asarray(ref, np.float32), np.asarray(got, np.float32)
    err = np.abs(ref - got)
    print(f"  {name}: max diff {err.max():.4g}, mean {err.mean():.3g} (values up to {np.abs(ref).max():.3g})")
    return err

def to_fp32(model):
    """homr's segnet is stored in fp16; onnx2torch and coremltools want fp32 in, fp16 out."""
    g = model.graph
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT16:
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
    for n in g.node:
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to" and a.i == TensorProto.FLOAT16:
                a.i = TensorProto.FLOAT
            if a.name == "value" and a.t.data_type == TensorProto.FLOAT16:
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32)))
    for v in list(g.input) + list(g.output) + list(g.value_info):
        if v.type.tensor_type.elem_type == TensorProto.FLOAT16:
            v.type.tensor_type.elem_type = TensorProto.FLOAT
    return model

def allow_newer_ops():
    """onnx2torch knows Resize only up to opset 13; homr's models are opset 18. The extra
    attributes opset 18 added (antialias, keep_aspect_ratio_policy) are at their defaults
    in homr's models, so the opset 13 converter gives the same result."""
    from onnx2torch.node_converters import registry as r
    for desc, fn in list(r._CONVERTER_REGISTRY.items()):
        if desc.operation_type == "Resize" and desc.version == 13:
            for v in (18, 19):
                r._CONVERTER_REGISTRY[r.OperationDescription(domain=desc.domain, operation_type="Resize", version=v)] = fn

allow_newer_ops()

def segnet():
    onnx_path = f"{SRC}/segnet.onnx"
    model = to_fp32(onnx.load(onnx_path))
    net = convert(model).eval()
    x = np.random.default_rng(0).uniform(0, 255, (1, 3, 320, 320)).astype(np.float32)
    ref = ort.InferenceSession(onnx_path).run(None, {"input": x.astype(np.float16)})[0]
    with torch.no_grad():
        report("pytorch vs onnx", ref, net(torch.from_numpy(x)).numpy())
        traced = torch.jit.trace(net, torch.from_numpy(x))
    ml = ct.convert(traced, inputs=[ct.TensorType(name="input", shape=x.shape)],
                    outputs=[ct.TensorType(name="output")],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    ml.short_description = "homr segmentation (staff, symbols, stems/rests, noteheads, clefs/keys), one 320x320 tile"
    out = f"{MODELS}/segnet.mlpackage"
    ml.save(out)
    t = time.time(); got = ml.predict({"input": x})["output"]; print(f"  Core ML on the Mac: {time.time()-t:.2f} s")
    err = report("core ml vs onnx", ref, got)
    # What matters is the class each pixel gets (argmax over the 6 channels).
    agree = (ref.argmax(1) == got.argmax(1)).mean()
    print(f"  same class per pixel: {agree:.2%}")
    print(f"  wrote {out}")

def encoder():
    """Staff image (1 x 1 x 256 x 1280, grey) -> context for the decoder (1 x 1280 x 512)."""
    onnx_path = f"{SRC}/encoder.onnx"
    net = convert(onnx.load(onnx_path)).eval()
    x = np.random.default_rng(0).uniform(-1, 1, (1, 1, 256, 1280)).astype(np.float32)
    ref = ort.InferenceSession(onnx_path).run(None, {"input": x})[0]
    with torch.no_grad():
        report("pytorch vs onnx", ref, net(torch.from_numpy(x)).numpy())
        traced = torch.jit.trace(net, torch.from_numpy(x))
    ml = ct.convert(traced, inputs=[ct.TensorType(name="input", shape=x.shape)],
                    outputs=[ct.TensorType(name="output")],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    ml.short_description = "homr transformer encoder: one dewarped staff, 256x1280 grey"
    out = f"{MODELS}/encoder.mlpackage"
    ml.save(out)
    t = time.time(); got = ml.predict({"input": x})["output"]; print(f"  Core ML on the Mac: {time.time()-t:.2f} s")
    report("core ml vs onnx", ref, got)
    cos = (ref * got).sum(-1) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(got, axis=-1))
    print(f"  cosine per position: min {cos.min():.4f}")
    print(f"  wrote {out}")

if __name__ == "__main__":
    for name in sys.argv[1:] or ["segnet"]:
        print(name); globals()[name]()
