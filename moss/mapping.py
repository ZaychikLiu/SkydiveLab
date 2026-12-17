"""Offline metadata audit. Optional per-layer loading from local safetensors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

REVISION = "44c06696c7436d8b9f7dd0f21d5042c49218552c"
DIGESTS = {
    "config.json": "ebab52596af175380fa83ca991c6c6ed7a9ac314fb044d13855e8b5eb2b5580a",
    "model.safetensors.index.json": "25dc84c05625b956cfdb5fb5dd571ed4c725d9f42f42affd223d220d23bd0726",
}
SHARDS = {
    "model-00001-of-00005.safetensors": "3fe2d46a92e3c036e8dfbb2519f65415f8f1ab4f731ffdcb9c8bbff4e66fc3d6",
    "model-00002-of-00005.safetensors": "18f3579907933bad721053b3ac405c51045db4539fedcc7ee3c8db79e79f70e5",
    "model-00003-of-00005.safetensors": "cecf1e02afe5c7250bb43d6b6e99c7cb430a02afc07a2d697ab1dc4b5f784567",
    "model-00004-of-00005.safetensors": "57d794a266a1283d209d054114d9888a6a6b36a0af87fbf314c92b76c89dc294",
    "model-00005-of-00005.safetensors": "34009172ba732eb447caf1293126bba35eb934a622677ac7c24bb2d6af462b0d"
}
LAYERS = tuple(range(2, 48, 4))
SHAPES = {
    "input_layernorm.weight": (4096,),
    "post_attention_layernorm.weight": (4096,),
    "cross_attn.q_norm.weight": (128,),
    "cross_attn.k_norm.weight": (128,),
    "cross_attn.q_proj.weight": (4096, 4096),
    "cross_attn.k_proj.weight": (1024, 4096),
    "cross_attn.v_proj.weight": (1024, 4096),
    "cross_attn.o_proj.weight": (4096, 4096),
    "cross_attn_attn_gate": (1,),
    "cross_attn_mlp_gate": (1,),
    "mlp.gate_proj.weight": (12288, 4096),
    "mlp.up_proj.weight": (12288, 4096),
    "mlp.down_proj.weight": (4096, 12288),
}


def audit(root):
    data = {}
    for name, digest in DIGESTS.items():
        contents = (Path(root) / name).read_bytes()
        if sha256(contents).hexdigest() != digest:
            raise ValueError(f"{name} differs from {REVISION}")
        data[name] = json.loads(contents)
    index = data["model.safetensors.index.json"]
    names = index["weight_map"]
    layers = data["config.json"]["text_config"]["cross_attention_layers"]
    if tuple(layers) != LAYERS:
        raise ValueError("unexpected cross layers")
    mapping = {}
    for layer in layers:
        prefix = f"model.language_model.layers.{layer}."
        tensors = {k[len(prefix):]: v for k, v in names.items() if k.startswith(prefix)}
        if tensors.keys() != SHAPES.keys():
            raise ValueError(f"unexpected keys in layer {layer}")
        mapping[layer] = tensors
    return mapping, index["metadata"]["total_size"]


def load_layer(root, layer):
    """Requires local shards, safetensors and JAX. No Hub Python modules imported."""
    from safetensors import safe_open
    files = audit(root)[0][layer]
    weights = {}
    for shard in sorted(set(files.values())):
        with safe_open(str(Path(root) / shard), framework="flax") as fd:
            for key, source in files.items():
                if source == shard:
                    value = fd.get_tensor(f"model.language_model.layers.{layer}.{key}")
                    if value.shape != SHAPES[key] or str(value.dtype) != "bfloat16":
                        raise ValueError(f"unexpected shape or dtype of {key}")
                    weights[key] = value
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    mapping, size = audit(args.root)
    print(json.dumps(dict(revision=REVISION, total_bytes=size, weights_read=False,
                          cross_keys=sum(map(len, mapping.values())),
                          shards={i: sorted(set(m.values())) for i, m in mapping.items()})))
