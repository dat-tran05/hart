"""Generation-only memory changes for the local FP16 HART and Qwen checkpoints."""
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F


class CheckpointEmbedding(torch.nn.Module):
    """Gather requested BF16 rows from the checkpoint's CPU mapping before sending them to MPS."""

    def __init__(self, weight, padding_idx):
        super().__init__()
        # Keep the file mapping on CPU when the text model moves to MPS.
        self._mapped_weight = weight
        self.padding_idx = padding_idx
        # Hugging Face determines the model's device and dtype from its first parameter.
        self.anchor = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, input_ids):
        rows = F.embedding(input_ids.cpu(), self._mapped_weight, padding_idx=self.padding_idx)
        return rows.to(dtype=self.anchor.dtype).to(device=input_ids.device)


class CheckpointLinear(torch.nn.Module):
    """Materialize a read-only checkpoint matrix for one inference projection."""

    def __init__(self, weight):
        super().__init__()
        self._mapped_weight = weight
        self.calls = 0

    def forward(self, x):
        if self.training or not torch.is_inference_mode_enabled():
            raise RuntimeError("Checkpoint-backed projections require inference mode")
        weight = self._mapped_weight.to(device=x.device, dtype=x.dtype, non_blocking=True)
        self.calls += 1
        return F.linear(x, weight)


def stream_mlp_weights(model, checkpoint):
    directory = Path(checkpoint)
    if model.config.model_type != "qwen2":
        raise ValueError("The streamed text MLP requires Qwen2")
    index = directory / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    by_shard = {}
    for i, layer in enumerate(model.layers):
        for part in ("gate_proj", "up_proj", "down_proj"):
            key = f"model.layers.{i}.mlp.{part}.weight"
            shard = files[key] if files is not None else "model.safetensors"
            by_shard.setdefault(shard, []).append((layer.mlp, part, key))
    for shard, parts in by_shard.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as tensors:
            for mlp, part, key in parts:
                linear = getattr(mlp, part)
                weight = tensors.get_tensor(key)
                if (type(linear) is not torch.nn.Linear or linear.bias is not None
                        or weight.shape != linear.weight.shape or not weight.is_contiguous()
                        or weight.dtype != torch.bfloat16):
                    raise ValueError(f"Expected a dense BF16 Qwen2 projection for {key}")
                setattr(mlp, part, CheckpointLinear(weight))


def _same_rotary_tables(first, other):
    config = ("dim", "base", "max_position_embeddings", "max_seq_len_cached")
    buffers = {"inv_freq", "cos_cached", "sin_cached"}
    if (type(first) is not type(other) or any(True for _ in other.parameters())
            or first._buffers.keys() != buffers or other._buffers.keys() != buffers
            or any(getattr(first, name) != getattr(other, name) for name in config)):
        return False
    for name in buffers:
        a, b = getattr(first, name), getattr(other, name)
        if a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
            return False
    return True


def prepare_text_model(model, checkpoint):
    directory = Path(checkpoint)
    name = "model.embed_tokens.weight"
    index = directory / "model.safetensors.index.json"
    filename = json.loads(index.read_text())["weight_map"][name] if index.is_file() else "model.safetensors"
    embedding = model.get_input_embeddings()
    with safe_open(directory / filename, framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(name)
    if (model.config.model_type != "qwen2" or weight.dtype != torch.bfloat16
            or weight.shape != embedding.weight.shape or embedding.max_norm is not None):
        raise ValueError("The mapped input embedding requires a local BF16 Qwen2 checkpoint")
    model.set_input_embeddings(CheckpointEmbedding(weight, embedding.padding_idx))

    share_rotary_tables(model)


def share_rotary_tables(model):
    # These generated tables are immutable at the caption lengths processed by this worker.
    first = model.layers[0].self_attn.rotary_emb
    for layer in model.layers[1:]:
        rotary = layer.self_attn.rotary_emb
        if _same_rotary_tables(first, rotary):
            layer.self_attn.rotary_emb = first


def stream_compressed_text_model(model):
    """Stage the actual post-calibration FP16 values on CPU for per-call transfers."""
    embedding = model.get_input_embeddings()
    mapped = CheckpointEmbedding(embedding.weight.detach().cpu(), embedding.padding_idx)
    model.set_input_embeddings(mapped.to(embedding.weight).eval())
    for layer in model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(layer.mlp, name)
            if type(projection) is not torch.nn.Linear or projection.bias is not None:
                raise ValueError("Expected a bias-free Qwen2 MLP projection")
            setattr(layer.mlp, name, CheckpointLinear(projection.weight.detach().cpu()).eval())
    share_rotary_tables(model)
