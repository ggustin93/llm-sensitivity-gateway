"""Export multilingual-e5-{small|base} to ONNX (fp32), then quantize_dynamic to int8. Usage: e5_onnx_export.py [small|base]"""
import os, sys, torch
from transformers import AutoModel, AutoTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType
from common import snap, MODELS
size = sys.argv[1] if len(sys.argv) > 1 else "small"
p = snap(f"intfloat/multilingual-e5-{size}")
out = MODELS; os.makedirs(out, exist_ok=True)
m = AutoModel.from_pretrained(p).eval()
tok = AutoTokenizer.from_pretrained(p)
x = tok("query: bonjour le monde", return_tensors="pt")
fp32 = os.path.join(out, f"e5-{size}.onnx")
class W(torch.nn.Module):  # transformers 5 forward() order differs; pin the two inputs
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask):
        return s.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
torch.onnx.export(W(m), (x["input_ids"], x["attention_mask"]), fp32,
                  input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
                  dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                "last_hidden_state": {0: "b", 1: "s"}},
                  opset_version=17, dynamo=False)
q = os.path.join(out, f"e5-{size}-int8.onnx")
quantize_dynamic(fp32, q, weight_type=QuantType.QInt8)
for f in (fp32, q): print(f, os.path.getsize(f) / 1e6, "MB")
