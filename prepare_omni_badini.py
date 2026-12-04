"""Prepare a downloaded Badini OmniVoice checkpoint for the local MLX preview."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_audio.tts.models.omnivoice.convert import remap_backbone
from mlx_audio.tts.models.omnivoice.omnivoice import Model, OmniVoiceConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local Badini model files")
    parser.add_argument("codec", type=Path, help="Existing MLX audio_tokenizer directory")
    parser.add_argument("output", type=Path, help="New model directory for the preview")
    args = parser.parse_args()
    source, codec, output = (path.resolve() for path in (args.source, args.codec, args.output))

    if output.exists():
        parser.error("Choose a new output directory.")
    if not all((codec / name).is_file() for name in ("config.json", "model.safetensors")):
        parser.error("The codec directory needs its config.json and model.safetensors.")

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    model = Model(OmniVoiceConfig.from_dict(config))
    weights = mx.load(str(source / "model.safetensors"))
    model.load_weights(list(remap_backbone(weights, mx.bfloat16).items()))
    quantization = {"group_size": 64, "bits": 4, "mode": "affine"}
    nn.quantize(model, **quantization)
    parameters = dict(tree_flatten(model.parameters()))
    mx.eval(parameters)

    config.update(dtype="bfloat16", quantization=quantization, quantization_config=quantization)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "model"
        staging.mkdir()
        mx.save_safetensors(str(staging / "model.safetensors"), parameters)
        (staging / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        for name in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(source / name, staging / name)
        (staging / "audio_tokenizer").symlink_to(codec, target_is_directory=True)
        staging.rename(output)
    print(f"Prepared 4-bit Badini OmniVoice in {output}")


if __name__ == "__main__":
    main()
