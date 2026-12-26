# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "onnx>=1.17.0"]
# ///

"""
Write a smaller int8 copy of a Kokoro ONNX model.

    uv run scripts/quantize.py kokoro-v1.0.onnx

Only the stored weights are int8. The graph turns them back into float32 with
Cast and Mul, which onnxruntime folds once while loading, so the model computes
like the full precision one on every platform. Quantized operators are not
portable: ConvInteger returns NaN on Apple silicon and does not take int8
weights in onnxruntime before 1.24.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# Small tensors save nothing, and the (i)STFT bases need their full precision
MIN_SIZE = 1024
SKIP = "stft"


def _weights(graph: onnx.GraphProto) -> list[onnx.TensorProto]:
    return [
        tensor
        for tensor in graph.initializer
        if tensor.data_type == TensorProto.FLOAT
        and len(tensor.dims) >= 2
        and np.prod(tensor.dims) >= MIN_SIZE
        and SKIP not in tensor.name.lower()
    ]


def _to_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 values, with one scale per output channel."""
    # LSTM weights start with a direction axis
    first = 2 if weight.ndim == 3 and weight.shape[0] <= 2 else 1
    axes = tuple(range(first, weight.ndim))
    scale = np.abs(weight).max(axis=axes, keepdims=True) / 127
    scale = np.where(scale == 0, 1, scale).astype(np.float32)
    return np.round(weight / scale).astype(np.int8), scale


def quantize(source: Path, target: Path) -> None:
    """Store the weights of `source` as int8, restored while loading."""
    model = onnx.load(str(source))
    graph = model.graph
    restore = []

    for tensor in _weights(graph):
        name = tensor.name
        packed, scale = _to_int8(numpy_helper.to_array(tensor))
        tensor.CopyFrom(numpy_helper.from_array(packed, f"{name}_int8"))
        graph.initializer.append(numpy_helper.from_array(scale, f"{name}_scale"))
        restore += [
            helper.make_node(
                "Cast", [f"{name}_int8"], [f"{name}_float"], to=TensorProto.FLOAT
            ),
            helper.make_node("Mul", [f"{name}_float", f"{name}_scale"], [name]),
        ]

    nodes = [*restore, *graph.node]
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write an int8 copy of a model")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    target = args.model.with_suffix(".int8.onnx")
    quantize(args.model, target)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")
