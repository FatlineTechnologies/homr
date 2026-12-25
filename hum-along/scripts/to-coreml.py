"""Convert homr's ONNX models to Core ML (.mlpackage) for the iPhone, and check each against ONNX Runtime.

ONNX -> PyTorch (onnx2torch) -> Core ML (coremltools), fp16 weights.
Run: tools/omr/coreml-venv/bin/python -I scripts/to-coreml.py segnet encoder_kv decoder
(`encoder` alone still converts the bare encoder, which the app no longer uses.)
Reads tools/omr/models/<name>.onnx (scripts/fetch-models.sh), writes App/Models/<name>.mlpackage.
"""
import sys, time
import numpy as np, onnx, onnxruntime as ort, torch, coremltools as ct
from onnx import numpy_helper, TensorProto
from onnx2torch import convert
from torch import nn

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
    in homr's models, so the opset 13 converter gives the same result. Split (decoder): opset 18
    added num_outputs, which the v13 converter already takes from the number of outputs."""
    from onnx2torch.node_converters import registry as r
    for desc, fn in list(r._CONVERTER_REGISTRY.items()):
        if desc.operation_type in ("Resize", "Split") and desc.version == 13:
            for v in (18, 19):
                r._CONVERTER_REGISTRY[r.OperationDescription(domain=desc.domain, operation_type=desc.operation_type, version=v)] = fn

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

# --- Encoder + cross-attention keys and values ---------------------------------------------
def cross_weights():
    """The decoder's 16 cross-attention key/value weights (512 x 512), in cache order: for each
    cross-attention layer its key (cache_in 2, 6, 10, ...) then its value (3, 7, 11, ...)."""
    m = onnx.load(f"{SRC}/decoder.onnx"); g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    inits = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in g.initializer}
    out = {}
    for n in g.node:
        if n.op_type == "MultiHeadAttention" and not any(a.name == "unidirectional" and a.i for a in n.attribute):
            for inp, cache in ((n.input[1], n.input[6]), (n.input[2], n.input[7])):
                mm = prod[inp]
                assert mm.op_type == "MatMul" and mm.input[0] == "context", mm
                out[int(cache.removeprefix("cache_in"))] = inits[mm.input[1]]
    assert len(out) == 16
    return dict(sorted(out.items()))

class EncoderKV(nn.Module):
    """Encoder, then each cross-attention layer's key and value of the whole staff: the work
    decoder-first did once per staff (16 products over 1280 positions), now on the encoder's
    compute units. Outputs (1, 8, 1280, 64) each, named cache_out<j> as decoder-first's were."""
    def __init__(self, enc, weights):
        super().__init__(); self.enc = enc
        self.order = list(weights)
        self.w = nn.Parameter(torch.from_numpy(np.stack(list(weights.values()))), requires_grad=False)
    def forward(self, x):
        ctx = self.enc(x)                                   # (1, 1280, 512)
        kv = torch.einsum("bpd,kde->kbpe", ctx, self.w)     # (16, 1, 1280, 512)
        kv = kv.reshape(16, 1, CONTEXT, 8, 64).transpose(2, 3)
        return tuple(kv[i] for i in range(16))

def encoder_kv():
    weights = cross_weights()
    enc = convert(onnx.load(f"{SRC}/encoder.onnx")).eval()
    model = EncoderKV(enc, weights).eval()
    x = np.random.default_rng(0).uniform(-1, 1, (1, 1, 256, 1280)).astype(np.float32)
    # Reference: the decoder's own first step on this staff's context (ONNX Runtime, fp16).
    ctx = ort.InferenceSession(f"{SRC}/encoder.onnx").run(None, {"input": x})[0]
    sess = ort.InferenceSession(f"{SRC}/decoder.onnx")
    ref = sess.run(None, decoder_inputs(0, None, ctx.astype(np.float16), dtype=np.float16))
    names = [o.name for o in sess.get_outputs()]
    ref = dict(zip(names, ref))
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.from_numpy(x))
    out_names = [f"cache_out{j}" for j in weights]
    ml = ct.convert(traced, inputs=[ct.TensorType(name="input", shape=x.shape)],
                    outputs=[ct.TensorType(name=n) for n in out_names],
                    minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
    ml.short_description = ("homr encoder + the decoder's cross-attention keys and values for one staff "
                            "(256x1280 grey -> cache_out2,3,6,7,... as (1,8,1280,64)); fills decoder-step's cross-attention state")
    out = f"{MODELS}/encoder-kv.mlpackage"
    ml.save(out)
    t = time.time(); got = ml.predict({"input": x}); print(f"  Core ML on the Mac: {time.time()-t:.2f} s")
    worst = max(np.abs(ref[n].astype(np.float32) - got[n]).max() / (np.abs(ref[n]).max() + 1e-6) for n in out_names)
    print(f"  vs the decoder's own first-step caches (ONNX Runtime): worst relative diff {worst:.3g}")
    print(f"  wrote {out}")

# --- Decoder -------------------------------------------------------------------------------
# homr's fp16 decoder (tools/omr/models/decoder.onnx) uses two fused com.microsoft operators
# that onnx2torch doesn't know, plus one If node. These converters rebuild them in PyTorch.
from onnx2torch.node_converters.registry import add_converter
from onnx2torch.utils.common import OnnxMapping, OnnxToTorchModule, OperationConverterResult

OPSET = 18   # the decoder's main opset
def rename_ms_ops(model):
    """onnx2torch builds module names from the op's domain, and PyTorch rejects the "." in
    "com.microsoft". Move the two fused ops into the main domain under their own names."""
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in model.graph.node:
        # Unused optional inputs at the end ("" names) trip onnx2torch's Clip converter.
        while n.input and n.input[-1] == "" and n.op_type != "MultiHeadAttention":
            n.input.pop()
        if n.domain == "com.microsoft":
            n.domain = ""; n.op_type = "Ms" + n.op_type
        elif n.op_type == "ReduceMean" and len(n.input) == 2:
            # Opset 18 moved ReduceMean's axes to an input, which onnx2torch doesn't read yet.
            axes = inits[n.input[1]].tolist()
            n.op_type = "MsReduceMean"; del n.input[1:]
            n.attribute.append(onnx.helper.make_attribute("axes", axes if isinstance(axes, list) else [axes]))
    return model

class ReduceMean(nn.Module, OnnxToTorchModule):
    def __init__(self, axes, keepdims):
        super().__init__(); self.axes, self.keepdims = axes, keepdims
    def forward(self, x):
        return x.mean(dim=self.axes, keepdim=self.keepdims)

@add_converter(operation_type="MsReduceMean", version=OPSET)
def _rmean(node, graph):
    return OperationConverterResult(
        torch_module=ReduceMean(list(node.attributes["axes"]), bool(node.attributes.get("keepdims", 1))),
        onnx_mapping=OnnxMapping(inputs=tuple(node.input_values), outputs=tuple(node.output_values)))

class SkipLayerNorm(nn.Module, OnnxToTorchModule):
    """LayerNorm(input + skip [+ bias]); output 3 is the sum itself."""
    def __init__(self, eps, want_sum):
        super().__init__(); self.eps, self.want_sum = eps, want_sum
    def forward(self, x, skip, gamma, beta=None, bias=None):
        s = x + skip if bias is None else x + skip + bias
        out = nn.functional.layer_norm(s, s.shape[-1:], gamma, beta, self.eps)
        # Outputs 1 and 2 (mean, inverse std) are never used by homr's decoder.
        return (out, s, s, s) if self.want_sum else out

@add_converter(operation_type="MsSkipLayerNormalization", version=OPSET)
def _sln(node, graph):
    outs = node.output_values
    want_sum = len(outs) > 3 and outs[3] != ""
    return OperationConverterResult(
        torch_module=SkipLayerNorm(node.attributes.get("epsilon", 1e-12), want_sum),
        onnx_mapping=OnnxMapping(inputs=tuple(i for i in node.input_values if i),
                                 outputs=tuple(outs) if want_sum else (outs[0],)))

class MultiHeadAttention(nn.Module, OnnxToTorchModule):
    """q, k, v as (batch, seq, 512); past key/value (batch, heads, past, 64) are concatenated
    in front of the new key/value and returned as present key/value."""
    def __init__(self, heads, causal):
        super().__init__(); self.heads, self.causal = heads, causal
    # Set by StepDecoder while it traces: fixed-size buffers instead of growing caches.
    step = None

    def forward(self, q, k, v, past_k, past_v):
        # Sizes as Python constants (homr: 8 heads of 64), so the tracer doesn't turn them into casts.
        b, h, dh = 1, self.heads, 64; d = h * dh
        split = lambda t: t.reshape(b, -1, h, dh).transpose(1, 2)
        k, v = split(k), split(v)
        q = split(q)
        bias = None
        if MultiHeadAttention.step is not None:
            st = MultiHeadAttention.step
            if self.causal:
                # Self-attention: past_k is the whole buffer; this step's key goes in slot `pos`,
                # and the mask hides the slots after it.
                k = past_k * (1 - st["onehot"]) + k * st["onehot"]
                v = past_v * (1 - st["onehot"]) + v * st["onehot"]
                bias = st["mask"]
            else:
                # Cross-attention: the staff's 1280 keys plus the extra position-0 slot, fixed after
                # the first step; cross_bias weights the extra slot (see StepDecoder).
                k, v = past_k, past_v
                bias = st["cross_bias"]
        elif past_k.shape[2] > 0:   # empty on the first step (fixed when traced, so Core ML sees no 0-size tensor)
            k = torch.cat([past_k, k], 2); v = torch.cat([past_v, v], 2)
        att = (q @ k.transpose(-1, -2)) * dh ** -0.5
        if bias is not None:
            att = att + bias
        elif self.causal and q.shape[2] > 1:   # homr decodes one token at a time, so never taken
            sq, sk = q.shape[2], k.shape[2]
            att = att.masked_fill(torch.ones(sq, sk, dtype=torch.bool).triu(sk - sq + 1), float("-inf"))
        out = (att.softmax(-1) @ v).transpose(1, 2).reshape(b, -1, d)
        return out, k, v

@add_converter(operation_type="MsMultiHeadAttention", version=OPSET)
def _mha(node, graph):
    i = node.input_values
    assert not any(i[3:6]), "bias / mask inputs not supported"
    return OperationConverterResult(
        torch_module=MultiHeadAttention(node.attributes["num_heads"], bool(node.attributes.get("unidirectional", 0))),
        onnx_mapping=OnnxMapping(inputs=(i[0], i[1], i[2], i[6], i[7]), outputs=tuple(node.output_values)))

class Gather(nn.Module, OnnxToTorchModule):
    """ONNX Gather as index_select. onnx2torch's version indexes with x[..., idx], which the
    tracer turns into an int() cast that coremltools can't convert."""
    def __init__(self, axis):
        super().__init__(); self.axis = axis
    def forward(self, x, idx):
        a = self.axis % x.dim()
        i = idx.reshape(-1).long()
        i = torch.where(i < 0, i + x.shape[a], i)   # ONNX allows negative indices
        out = torch.index_select(x, a, i)
        return out.reshape(x.shape[:a] + idx.shape + x.shape[a + 1:])

def _gather(node, graph):
    return OperationConverterResult(torch_module=Gather(node.attributes.get("axis", 0)),
                                    onnx_mapping=OnnxMapping(inputs=tuple(node.input_values), outputs=tuple(node.output_values)))
from onnx2torch.node_converters import registry as _r
_r._CONVERTER_REGISTRY[_r.OperationDescription(domain="", operation_type="Gather", version=13)] = _gather

def resolve_if(model):
    """The decoder's one If squeezes the attention map when a dimension is 1, else passes it
    through. With batch 1 and one token per step it always takes the same branch, so replace it
    with that branch's node (onnx2torch has no If)."""
    g = model.graph
    for idx, n in enumerate(g.node):
        if n.op_type != "If": continue
        branches = {a.name: a.g for a in n.attribute}
        # Find which branch runs: ask ONNX Runtime for the condition on a step-0 input.
        probe = onnx.ModelProto(); probe.CopyFrom(model)
        probe.graph.output.append(onnx.helper.make_tensor_value_info(n.input[0], TensorProto.BOOL, None))
        cond = ort.InferenceSession(probe.SerializeToString()).run([n.input[0]], decoder_inputs(0, dtype=np.float16))[0]
        sub = branches["then_branch" if bool(cond) else "else_branch"]
        assert len(sub.node) == 1
        new = onnx.NodeProto(); new.CopyFrom(sub.node[0])
        del new.output[:]; new.output.extend(n.output)
        g.node.remove(n); g.node.insert(idx, new)
        print(f"  If → {new.op_type} (condition {bool(cond)})")
        return model
    return model

def add_attention_bias(model):
    """Add an input `attn_bias` (1, 1, 1, K) to the cross-attention scores that homr's attention
    map (the `attention` output, each symbol's position) is computed from. Zeros give homr's
    graph unchanged; the step model uses it for the extra position-0 slot (see StepDecoder)."""
    g = model.graph
    g.input.append(onnx.helper.make_tensor_value_info("attn_bias", TensorProto.FLOAT, [1, 1, 1, "K"]))
    for idx, n in enumerate(list(g.node)):
        if n.op_type == "Softmax" and "/attend/" in n.name:
            biased = n.input[0] + "_biased"
            g.node.insert(list(g.node).index(n), onnx.helper.make_node("Add", [n.input[0], "attn_bias"], [biased]))
            n.input[0] = biased
    return model

class ClipNorm(nn.Module, OnnxToTorchModule):
    """max(x, lo) / max over all of it. Replaces the Clip before homr's x**4 attention weights:
    the weights are normalised afterwards, so dividing by the largest first changes nothing,
    but in fp16 it keeps x**4 from underflowing to 0 (0/0 = NaN, or lost small weights)."""
    def __init__(self, lo):
        super().__init__(); self.lo = lo
    def forward(self, x):
        m = torch.clamp(x, min=self.lo)
        return m / m.max()

@add_converter(operation_type="MsClipNorm", version=OPSET)
def _clipnorm(node, graph):
    return OperationConverterResult(torch_module=ClipNorm(node.attributes["lo"]),
                                    onnx_mapping=OnnxMapping(inputs=(node.input_values[0],), outputs=tuple(node.output_values)))

def normalise_attention_clip(model):
    g = model.graph
    consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    consts |= {i.name: numpy_helper.to_array(i) for i in g.initializer}
    users = {}
    for n in g.node:
        for i in n.input: users.setdefault(i, []).append(n.op_type)
    for n in g.node:
        if n.op_type == "Clip" and users.get(n.output[0]) == ["Pow"]:
            lo = float(consts[n.input[1]])
            n.op_type = "MsClipNorm"; del n.input[1:]
            n.attribute.append(onnx.helper.make_attribute("lo", lo))
    return model

DEC_LAYERS = 16          # 8 blocks × (self-attention, cross-attention): 32 key/value caches
CONTEXT = 1280           # encoder positions for one staff
def decoder_inputs(step, cache=None, context=None, dtype=np.float32):
    """Inputs for one greedy decoding step, laid out as homr feeds them."""
    rng = np.random.default_rng(1)
    if context is None:
        context = rng.standard_normal((1, CONTEXT, 512)).astype(dtype)
    tok = lambda v: np.array([[v]], np.int64)
    feed = {"rhythms": tok(1 if step == 0 else 5), "pitchs": tok(0), "lifts": tok(0),
            "articulations": tok(0), "slurs": tok(0),
            "context": context if step == 0 else context[:, :1],
            "cache_len": np.array([step], np.int64)}
    for j in range(DEC_LAYERS * 2):
        feed[f"cache_in{j}"] = cache[j] if cache is not None else np.zeros((1, 8, 0, 64), dtype)
    return feed

class FlatDecoder(nn.Module):
    """onnx2torch returns each attention layer's present key and value together as one tuple;
    flatten them back into the 39 outputs ONNX has (7 heads, then cache_out0..31)."""
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, *inputs):
        flat = []
        for t in self.net(*inputs):
            flat.extend(t[1:] if isinstance(t, tuple) else [t])
        return tuple(flat)

DEC_OUT = ["out_rhythms", "out_pitchs", "out_lifts", "out_positions", "out_articulations", "out_slurs", "attention"]

def decoder():
    """One greedy step: tokens + context + 32 caches -> logits + 32 caches (one longer)."""
    onnx_path = f"{SRC}/decoder.onnx"
    sess = ort.InferenceSession(onnx_path)
    model = normalise_attention_clip(add_attention_bias(rename_ms_ops(to_fp32(resolve_if(onnx.load(onnx_path))))))
    net = FlatDecoder(convert(model)).eval()
    names = [o.name for o in model.graph.output]
    # Run 6 steps with ONNX Runtime (fp16) and with PyTorch (fp32) side by side.
    ctx = decoder_inputs(0)["context"]
    cache_ref = cache_pt = None
    for step in range(6):
        ref = sess.run(None, {k: (v.astype(np.float16) if v.dtype == np.float32 else v)
                              for k, v in decoder_inputs(step, cache_ref, ctx).items()})
        feed = decoder_inputs(step, cache_pt, ctx)
        feed["attn_bias"] = np.zeros((1, 1, 1, CONTEXT + step), np.float32)
        with torch.no_grad():
            got = net(*[torch.from_numpy(feed[i.name]) for i in model.graph.input])
        assert len(got) == len(names), (len(got), len(names))
        got = [t.numpy() for t in got]
        out = dict(zip(names, got)); refd = dict(zip(names, ref))
        same = all(refd[n].argmax(-1).item() == out[n].argmax(-1).item() for n in DEC_OUT[:6])
        err = max(np.abs(refd[n].astype(np.float32) - out[n]).max() for n in DEC_OUT[:6])
        att = np.abs(refd["attention"].astype(np.float32) - out["attention"]).max()
        print(f"  step {step}: same tokens {same}, max logit diff {err:.3g}, attention point off {att:.2g} px, "
              f"self-attention cache {out['cache_out0'].shape[2]}, cross-attention cache {out['cache_out2'].shape[2]}")
        cache_ref = ref[7:]; cache_pt = got[7:]
    to_coreml_decoder(net, model, ctx)

MAX_STEPS = 608          # homr's max_seq_len

def to_coreml_decoder(net, model, ctx):
    names = [o.name for o in model.graph.output]
    in_names = [i.name for i in model.graph.input]
    tok = lambda: ct.TensorType(shape=(1, 1), dtype=np.int32)
    tok_names = ["rhythms", "pitchs", "lifts", "articulations", "slurs"]
    outputs = [ct.TensorType(name=n) for n in names]

    # Reference run in PyTorch: steps 0..3, keeping the inputs of each step.
    feeds, refs, cache = [], [], None
    for step in range(8):
        feed = decoder_inputs(step, cache, ctx)
        feed["attn_bias"] = np.zeros((1, 1, 1, CONTEXT + step), np.float32)
        with torch.no_grad():
            got = [t.numpy() for t in net(*[torch.from_numpy(feed[n]) for n in in_names])]
        feeds.append(feed); refs.append(got); cache = got[7:]

    def check(ml, step, feed, state=None):
        t = time.time(); out = ml.predict(feed, state) if state else ml.predict(feed); dt = time.time() - t
        ref = dict(zip(names, refs[step]))
        same = all(ref[n].argmax(-1).item() == out[n].argmax(-1).item() for n in DEC_OUT[:6])
        err = max(np.abs(ref[n] - out[n]).max() for n in DEC_OUT[:6])
        att = np.abs(ref["attention"] - out["attention"]).max()
        print(f"  step {step}: same tokens {same}, max logit diff {err:.3g}, attention point off {att:.2g} px, {dt*1000:.0f} ms on the Mac")
        return out

    # decoder-step: fixed sizes, the 32 caches kept in the model as state (iOS 18).
    step_model = StepDecoder(net).eval()
    ex = [torch.from_numpy(feeds[1][n]) for n in tok_names] + [torch.tensor([1], dtype=torch.int32)]
    with torch.no_grad():
        traced = torch.jit.trace(step_model, ex, check_trace=False)
    states = [ct.StateType(wrapped_type=ct.TensorType(shape=tuple(step_model.get_buffer(f"cache{j}").shape),
                                                      dtype=np.float16), name=f"cache{j}")
              for j in range(DEC_LAYERS * 2)]
    ml = ct.convert(traced, inputs=[ct.TensorType(name=n, shape=(1, 1), dtype=np.int32) for n in tok_names]
                    + [ct.TensorType(name="pos", shape=(1,), dtype=np.int32)],
                    outputs=outputs[:7], states=states, minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16)
    ml.short_description = ("homr transformer decoder, steps 0..607: last tokens + step number -> logits. "
                            "State cache0..31: before step 0 write encoder-kv's cross-attention caches into slots 0..1279 "
                            "of cache 2,3,6,7,... and slot 0 again into slot 1280.")
    ml.save(f"{MODELS}/decoder-step.mlpackage"); print(f"  wrote {MODELS}/decoder-step.mlpackage")

    # Step 1..: start from the first step's caches, as the app will.
    state = ml.make_state()
    first_caches = refs[0][7:]
    for j, c in enumerate(first_caches):
        # Python's write_state takes fp32 only (the model stores fp16).
        buf = np.zeros(tuple(step_model.get_buffer(f"cache{j}").shape), np.float32)
        buf[:, :, :c.shape[2]] = c
        if j % 4 >= 2:
            buf[:, :, CONTEXT] = c[:, :, 0]   # the extra slot: position 0 again
        state.write_state(f"cache{j}", buf)
    for step in range(1, len(feeds)):
        f = feeds[step]
        feed = {n: f[n].astype(np.int32) for n in tok_names} | {"pos": np.array([step], np.int32)}
        check(ml, step, feed, state)

    # From step 0, with only the cross-attention caches (what encoder-kv gives): no decoder-first.
    print("  decoder-step from step 0, cross-attention caches only:")
    state = ml.make_state()
    for j, c in enumerate(first_caches):
        if j % 4 >= 2:
            buf = np.zeros(tuple(step_model.get_buffer(f"cache{j}").shape), np.float32)
            buf[:, :, :CONTEXT] = c; buf[:, :, CONTEXT] = c[:, :, 0]
            state.write_state(f"cache{j}", buf)
    for step in range(len(feeds)):
        f = feeds[step]
        feed = {n: f[n].astype(np.int32) for n in tok_names} | {"pos": np.array([step], np.int32)}
        check(ml, step, feed, state)

SELF_SLOTS = MAX_STEPS   # self-attention buffer: one slot per decoding step

class StepDecoder(nn.Module):
    """Decoder steps 1.. with fixed shapes. cache0..31 are buffers (Core ML state); only the
    self-attention ones change, one slot per step."""
    def __init__(self, net):
        super().__init__(); self.net = net
        for j in range(DEC_LAYERS * 2):
            slots = SELF_SLOTS if j % 4 < 2 else CONTEXT + 1  # cache 0,1 self; 2,3 cross; repeating
            self.register_buffer(f"cache{j}", torch.zeros(1, 8, slots, 64, dtype=torch.float16))
    def forward(self, rhythms, pitchs, lifts, articulations, slurs, pos):
        slots = torch.arange(SELF_SLOTS, dtype=torch.int32)
        onehot = (slots == pos).to(torch.float32).reshape(1, 1, SELF_SLOTS, 1)
        mask = torch.where(slots <= pos, 0.0, -1e4).reshape(1, 1, 1, SELF_SLOTS)
        # Cross-attention: homr appends the key of encoder position 0 again on every step, so at
        # step `pos` it holds `pos` copies of it after the 1280. Slot 1280 holds one copy, and a
        # log(pos) bias counts it `pos` times: the same softmax, and homr's attention map (which
        # keeps only the first 1280) gets the same total too.
        # At step 0 there are no copies yet: the extra slot is muted (-1e4, fp16-safe -inf).
        extra = (torch.arange(CONTEXT + 1) == CONTEXT).to(torch.float32)
        p = pos.to(torch.float32)
        weight = torch.where(p > 0, torch.log(torch.clamp(p, min=1.0)), torch.full_like(p, -1e4))
        cross_bias = (extra * weight).reshape(1, 1, 1, CONTEXT + 1)
        MultiHeadAttention.step = {"onehot": onehot, "mask": mask, "cross_bias": cross_bias}
        try:
            caches = [getattr(self, f"cache{j}").to(torch.float32) for j in range(DEC_LAYERS * 2)]
            outs = self.net(rhythms.long(), pitchs.long(), lifts.long(), articulations.long(), slurs.long(),
                            torch.zeros(1, 1, 512), pos.long(), *caches, cross_bias)
        finally:
            MultiHeadAttention.step = None
        for j in range(DEC_LAYERS * 2):
            if j % 4 < 2:
                getattr(self, f"cache{j}")[:] = outs[7 + j].to(torch.float16)
        return outs[:7]

if __name__ == "__main__":
    for name in sys.argv[1:] or ["segnet"]:
        print(name); globals()[name]()
