from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


PRECISIONS = ("fp32", "fp16", "int8")
GRANULARITIES = ("per_tensor", "per_channel")
CLIP_METHODS = ("minmax", "percentile", "mse")
CALIBRATIONS = ("all", "two_class", "first_8", "one_class")
DEFAULT_BITS = 8
DEFAULT_PERCENTILE = 99.9
MSE_CANDIDATES = 32
SCALE_BYTES = 4
ZERO_BYTES = 4
DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}


class TensorError(ValueError):
    pass


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]
    data: tuple[float, ...]
    dtype: str = "fp32"

    def __post_init__(self) -> None:
        if not self.shape or any(d <= 0 for d in self.shape):
            raise TensorError(f"{self.name}: shape {self.shape} is not a shape")
        if self.dtype not in DTYPE_BYTES:
            raise TensorError(f"{self.name}: unknown dtype {self.dtype!r}")
        if len(self.data) != elements(self.shape):
            raise TensorError(
                f"{self.name}: shape {self.shape} wants {elements(self.shape)} "
                f"values, got {len(self.data)}"
            )

    @property
    def parameters(self) -> int:
        return elements(self.shape)

    @property
    def channels(self) -> int:
        return self.shape[0]

    @property
    def channel_stride(self) -> int:
        return elements(self.shape[1:]) if len(self.shape) > 1 else 1


@dataclass(frozen=True)
class Sample:
    layer: str
    cls: int
    data: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.data:
            raise TensorError(f"{self.layer}: an empty activation sample")


@dataclass(frozen=True)
class Quantized:
    name: str
    shape: tuple[int, ...]
    codes: tuple[int, ...]
    scales: tuple[float, ...]
    zeros: tuple[int, ...]
    bits: int
    granularity: str
    symmetric: bool
    clipped: int = 0

    @property
    def parameters(self) -> int:
        return elements(self.shape)

    @property
    def channels(self) -> int:
        return self.shape[0]

    @property
    def channel_stride(self) -> int:
        return elements(self.shape[1:]) if len(self.shape) > 1 else 1

    @property
    def scale_count(self) -> int:
        return len(self.scales)

    @property
    def clipped_fraction(self) -> float:
        return round(self.clipped / len(self.codes), 8) if self.codes else 0.0


def elements(shape: Sequence[int]) -> int:
    count = 1
    for dimension in shape:
        count *= int(dimension)
    return count


def dtype_bytes(dtype: str) -> float:
    if dtype not in DTYPE_BYTES:
        raise TensorError(f"unknown dtype {dtype!r}; known: {sorted(DTYPE_BYTES)}")
    return DTYPE_BYTES[dtype]


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def _qmin_qmax(bits: int, symmetric: bool) -> tuple[int, int]:
    bits = int(bits)
    if bits < 2:
        raise TensorError(f"{bits} bits cannot carry a range")
    if symmetric:
        return -(2 ** (bits - 1)) + 1, 2 ** (bits - 1) - 1
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def _scale_zero(rmin: float, rmax: float, bits: int,
                symmetric: bool) -> tuple[float, int]:
    qmin, qmax = _qmin_qmax(bits, symmetric)
    lo, hi = float(min(rmin, rmax)), float(max(rmin, rmax))
    if symmetric:
        magnitude = max(abs(lo), abs(hi))
        lo, hi = -magnitude, magnitude
    else:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        return 1.0, 0
    scale = (hi - lo) / (qmax - qmin)
    if symmetric:
        return scale, 0
    zero = _round_half_up(qmin - lo / scale)
    return scale, max(qmin, min(qmax, zero))


def _channel_slice(tensor: Tensor, channel: int) -> tuple[int, int]:
    if not 0 <= channel < tensor.channels:
        raise TensorError(
            f"{tensor.name}: no channel {channel} in {tensor.channels}"
        )
    stride = tensor.channel_stride
    return channel * stride, (channel + 1) * stride


def _range_of(values: Sequence[float], method: str = "minmax",
              percentile: float = DEFAULT_PERCENTILE,
              bits: int = DEFAULT_BITS) -> tuple[float, float]:
    vals = [float(value) for value in values]
    if not vals:
        raise TensorError("no values to take a range over")
    if method not in CLIP_METHODS:
        raise TensorError(f"unknown clip method {method!r}; known: {list(CLIP_METHODS)}")
    if method == "minmax":
        return min(vals), max(vals)
    if method == "percentile":
        if not 0.0 < float(percentile) <= 100.0:
            raise TensorError(f"percentile {percentile} is not in (0, 100]")
        ordered = sorted(vals)
        count = len(ordered)
        low_index = min(count - 1, int(math.floor((100.0 - float(percentile)) / 200.0 * count)))
        high_index = max(0, count - 1 - low_index)
        return ordered[min(low_index, high_index)], ordered[max(low_index, high_index)]

    lo0, hi0 = min(vals), max(vals)
    qmin, qmax = _qmin_qmax(bits, False)
    levels = float(qmax - qmin)
    best: tuple[float, float, float] | None = None
    for k in range(1, MSE_CANDIDATES + 1):
        fraction = float(k) / MSE_CANDIDATES
        lo, hi = lo0 * fraction, hi0 * fraction
        if hi <= lo:
            continue
        step = (hi - lo) / levels
        error = sum((value - min(hi, max(lo, value))) ** 2 for value in vals)
        error += len(vals) * step * step / 12.0
        if best is None or error < best[0]:
            best = (error, lo, hi)
    if best is None:
        raise TensorError("the MSE search found no usable clip")
    return best[1], best[2]


def select_calibration(activations: Sequence[Sample],
                       policy: str = "all") -> tuple[float, ...]:
    acts = tuple(activations)
    if policy == "all":
        chosen = acts
    elif policy == "two_class":
        chosen = tuple(sample for sample in acts if sample.cls in (0, 1))
    elif policy == "first_8":
        chosen = acts[:8]
    elif policy == "one_class":
        chosen = tuple(sample for sample in acts if sample.cls == 0)
    else:
        raise TensorError(
            f"unknown calibration policy {policy!r}; known: {list(CALIBRATIONS)}"
        )
    if not chosen:
        raise TensorError(f"calibration policy {policy!r} selected no samples")
    return tuple(value for sample in chosen for value in sample.data)


def quantize_tensor(tensor: Tensor, bits: int = DEFAULT_BITS,
                    granularity: str = "per_tensor", symmetric: bool = True,
                    clip: str = "minmax",
                    percentile: float = DEFAULT_PERCENTILE,
                    given_range: tuple[float, float] | None = None) -> Quantized:
    if granularity not in GRANULARITIES or clip not in CLIP_METHODS:
        raise TensorError(
            f"{tensor.name}: unknown granularity {granularity!r} or clip {clip!r}"
        )
    qmin, qmax = _qmin_qmax(bits, symmetric)
    if granularity == "per_channel":
        groups = [_channel_slice(tensor, channel) for channel in range(tensor.channels)]
    else:
        groups = [(0, len(tensor.data))]

    codes = [0] * len(tensor.data)
    scales: list[float] = []
    zeros: list[int] = []
    clipped = 0
    for lo, hi in groups:
        if given_range is not None:
            rlo, rhi = float(given_range[0]), float(given_range[1])
        else:
            rlo, rhi = _range_of(tensor.data[lo:hi], clip, percentile, bits)
        scale, zero = _scale_zero(rlo, rhi, bits, symmetric)
        scales.append(scale)
        zeros.append(zero)
        for index in range(lo, hi):
            code = _round_half_up(tensor.data[index] / scale) + zero
            if code < qmin or code > qmax:
                clipped += 1
            codes[index] = max(qmin, min(qmax, code))

    return Quantized(
        name=tensor.name,
        shape=tuple(tensor.shape),
        codes=tuple(codes),
        scales=tuple(scales),
        zeros=tuple(zeros),
        bits=int(bits),
        granularity=granularity,
        symmetric=bool(symmetric),
        clipped=clipped,
    )


def dequantize(quantized: Quantized) -> Tensor:
    stride = quantized.channel_stride if quantized.granularity == "per_channel" else len(quantized.codes)
    if stride <= 0:
        raise TensorError(f"{quantized.name}: invalid channel stride {stride}")
    values = []
    for index, code in enumerate(quantized.codes):
        group = index // stride
        if group >= len(quantized.scales):
            raise TensorError(f"{quantized.name}: invalid group index {group}")
        values.append(round(
            quantized.scales[group] * (int(code) - quantized.zeros[group]),
            8,
        ))
    return Tensor(
        name=quantized.name,
        shape=quantized.shape,
        data=tuple(values),
        dtype="fp32",
    )


def to_fp16(t: Tensor) -> Tensor:
    out = []
    for v in t.data:
        if not -65504.0 <= v <= 65504.0:
            raise TensorError(
                f"{t.name}: {v} is outside binary16's range; FP16 would store "
                "infinity and every number after this one would be a lie"
            )
        out.append(round(struct.unpack("e", struct.pack("e", float(v)))[0], 8))
    return Tensor(name=t.name, shape=t.shape, data=tuple(out), dtype="fp16")


def as_tensor(name: str, values: Sequence[float]) -> Tensor:
    vals = tuple(float(value) for value in values)
    if not vals:
        raise TensorError(f"{name}: no values")
    return Tensor(name=name, shape=(len(vals),), data=vals, dtype="fp32")


def quantization_error(before: Sequence[Tensor],
                       after: Sequence[Tensor]) -> dict[str, float]:
    if len(before) != len(after):
        raise TensorError(
            f"before and after lists have different lengths: {len(before)} vs {len(after)}"
        )
    squared_error = 0.0
    squared_magnitude = 0.0
    worst = 0.0
    for original, reconstructed in zip(before, after):
        if len(original.data) != len(reconstructed.data):
            raise TensorError("before and after tensors have different lengths")
        for left, right in zip(original.data, reconstructed.data):
            difference = left - right
            squared_error += difference * difference
            squared_magnitude += left * left
            worst = max(worst, abs(difference))
    frobenius = math.sqrt(squared_error)
    return {
        "frobenius": round(frobenius, 8),
        "relative": round(frobenius / math.sqrt(squared_magnitude), 8)
        if squared_magnitude > 0.0 else 0.0,
        "max_abs": round(worst, 8),
    }


def total_parameters(tensors: Sequence[Tensor]) -> int:
    return sum(tensor.parameters for tensor in tensors)


def bytes_stored(tensors: Sequence[Tensor], precision: str = "fp32",
                 granularity: str = "per_tensor") -> int:
    if precision not in PRECISIONS or granularity not in GRANULARITIES:
        raise TensorError(
            f"unknown precision {precision!r} or granularity {granularity!r}; known precisions: {list(PRECISIONS)}, known granularities: {list(GRANULARITIES)}"
        )
    per = dtype_bytes(precision)
    total = 0.0
    for t in tensors:
        total += t.parameters * per
        if precision == "int8":
            groups = t.channels if granularity == "per_channel" else 1
            total += groups * (SCALE_BYTES + ZERO_BYTES)
    return int(total)


def effective_bits(tensors: Sequence[Tensor], precision: str = "fp32",
                   granularity: str = "per_tensor") -> float:
    parameter_count = total_parameters(tensors)
    if parameter_count <= 0:
        raise TensorError("no parameters to compute effective bits")
    return round(bytes_stored(tensors, precision, granularity) * 8.0 / parameter_count, 4)


def precision_row(model_name: str, config: Mapping[str, Any],
                  tensors: Sequence[Tensor],
                  calibration_values: Sequence[float],
                  all_values: Sequence[float]) -> dict[str, Any]:
    label = config.get("label")
    precision = config.get("precision", "fp32")
    granularity = config.get("granularity", "per_tensor")
    symmetric = config.get("symmetric", True)
    clip = config.get("clip", "minmax")
    percentile = config.get("percentile", DEFAULT_PERCENTILE)
    calibration = config.get("calibration")

    if precision not in PRECISIONS:
        raise TensorError(f"unknown precision {precision!r}; known: {list(PRECISIONS)}")
    if not label:
        raise TensorError("config missing or empty label")
    if precision == "int8" and granularity not in GRANULARITIES:
        raise TensorError(f"unknown granularity {granularity!r}")

    if precision == "int8":
        quantized = [
            quantize_tensor(tensor, DEFAULT_BITS, granularity, symmetric,
                            clip, percentile)
            for tensor in tensors
        ]
        after = [dequantize(item) for item in quantized]
        scale_count = sum(item.scale_count for item in quantized)
    elif precision == "fp16":
        after = [to_fp16(tensor) for tensor in tensors]
        scale_count = 0
    else:
        after = list(tensors)
        scale_count = 0

    acts = as_tensor("activations", all_values)
    if precision == "int8":
        rlo, rhi = _range_of(calibration_values, clip, percentile, DEFAULT_BITS)
        quantized_acts = quantize_tensor(
            acts, DEFAULT_BITS, "per_tensor", False,
            clip, percentile, given_range=(rlo, rhi),
        )
        act_after = dequantize(quantized_acts)
        clipped = quantized_acts.clipped_fraction
    else:
        rlo, rhi = min(acts.data), max(acts.data)
        act_after = to_fp16(acts) if precision == "fp16" else acts
        clipped = 0.0

    return {
        "model": str(model_name),
        "label": label,
        "precision": precision,
        "granularity": granularity if precision == "int8" else "n/a",
        "symmetric": symmetric if precision == "int8" else None,
        "calibration": calibration if precision == "int8" else "not calibrated",
        "clip": clip if precision == "int8" else "n/a",
        "parameters": total_parameters(tensors),
        "weight_error": quantization_error(tensors, after)["relative"],
        "activation_error": quantization_error([acts], [act_after])["relative"],
        "clipped_fraction": clipped,
        "activation_range": [round(float(rlo), 8), round(float(rhi), 8)],
        "scale_count": scale_count,
        "bytes_stored": bytes_stored(tensors, precision, granularity),
        "effective_bits": effective_bits(tensors, precision, granularity),
    }


def sweep_precisions(
    model: Mapping[str, Any],
    configs: Sequence[Mapping[str, Any]],
) -> tuple[dict, ...]:
    activations = model.get("activations")
    if not activations:
        raise TensorError("model has no activation samples for INT8 calibration")

    tensors = list(model["tensors"])
    activation_samples = tuple(activations)
    all_values = tuple(
        value
        for sample in activation_samples
        for value in tuple(sample.data)
    )

    rows: list[dict] = []
    seen_labels: set[str] = set()
    for config in configs:
        effective_label = config.get("label") or config.get("precision", "") or ""

        if effective_label in seen_labels:
            raise TensorError(f"duplicate configuration label: {effective_label!r}")
        seen_labels.add(effective_label)

        effective_config = dict(config)
        effective_config["label"] = effective_label
        calibration_values = select_calibration(
            activation_samples,
            effective_config.get("calibration", "all"),
        )
        rows.append(precision_row(
            str(model["name"]),
            effective_config,
            tensors,
            calibration_values,
            all_values,
        ))

    if not rows:
        raise TensorError("no precision configurations were provided")
    return tuple(rows)


def main() -> None:
    model = {
        "name": "assignment3_demo",
        "tensors": [
            Tensor(
                "layer1.weights",
                (4,),
                (1.0, -1.0, 0.5, -0.5),
                "fp32",
            ),
            Tensor(
                "layer2.weights",
                (4,),
                (0.8, -0.2, 0.4, -0.9),
                "fp32",
            ),
        ],
        "activations": [
            Sample("conv1", 0, (1.0, 0.5, -0.5, -1.0)),
            Sample("conv1", 1, (2.0, 1.0, -1.0, -2.0)),
            Sample("conv1", 2, (0.8, 0.4, -0.4, -0.8)),
            Sample("conv1", 3, (1.6, 0.8, -0.8, -1.6)),
        ],
    }

    configs = [
        {"precision": "fp32"},
        {"precision": "fp16"},
        {
            "label": "INT8 Per-Tensor (All)",
            "precision": "int8",
            "granularity": "per_tensor",
            "symmetric": False,
            "clip": "minmax",
            "calibration": "all",
        },
        {
            "label": "INT8 Per-Channel (Class 0)",
            "precision": "int8",
            "granularity": "per_channel",
            "symmetric": True,
            "clip": "minmax",
            "calibration": "one_class",
        },
    ]

    rows = sweep_precisions(model, configs)

    import json

    print(json.dumps({
        "model": model["name"],
        "configurations": list(rows),
    }, indent=2))


if __name__ == "__main__":
    main()
