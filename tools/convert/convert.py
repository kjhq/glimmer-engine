"""Build a Muse Glimmer .basalt model file from a safetensors checkpoint, or check one against its source.

    python3 tools/convert/convert.py --checkpoint DIR --out MODEL.basalt [--drafter DIR] [--vision-from DIR] \\
        [--name NAME] [--max-part-gb GB] [--force]
    python3 tools/convert/convert.py --verify PACK.basalt --checkpoint DIR [--drafter DIR] [--vision-from DIR]

From Meta's Muse Glimmer 1.5 NVFP4 release (tools/convert/checkpoint_museglimmer.py)
  --checkpoint DIR   meta-models/Muse-Glimmer-1.5-30B-NVFP4: every NVFP4 matrix (projections, embedding, head) keeps its
                     codes and scales as NVFP4_PLANES, an attention layer's q, gate, k and v as one matrix; norms F32;
                     the vision tower's bytes as released; tokenizer and metadata from the release's files
  --drafter DIR      Meta's DFlash 2 drafter for it (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) as dflash.*
                     tensors: its NVFP4 projections as NVFP4_PLANES, the rest BF16, every byte as released. --verify
                     takes the same --drafter DIR and compares every drafter tensor byte for byte
From a BF16 checkpoint of the model (meta-models/Muse-Glimmer-1.5-30B or a tune of it; config.json names no quantization)
  --checkpoint DIR   an 8-bit pack: every text matrix rounded to MXFP8 (type 46, one power-of-two scale per 32 values),
                     norms BF16
  --vision-from DIR  the vision tower taken from the NVFP4 release in DIR, every byte as released (a BF16 tower is not
                     rounded); without it the pack has no tower. --verify takes the same --vision-from DIR

Needs numpy and regex. Upstream Basalt (https://github.com/jesdga95/basalt) converts other models.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, tokenizer
import model_sections as S  # noqa: E402
from convert_job import Job, die, fingerprint  # noqa: E402
from model_file import ModelWriter  # noqa: E402

UPSTREAM = "https://github.com/jesdga95/basalt"


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` a checkpoint directory's config.json names; None without a readable one."""
    try:
        return json.loads((d / "config.json").read_text(encoding="utf-8")).get("model_type")
    except (OSError, ValueError, AttributeError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", metavar="DIR", required=True, help="the Muse Glimmer checkpoint (NVFP4 release, or BF16)")
    ap.add_argument("--out", metavar="MODEL.basalt", help="the .basalt file to write")
    ap.add_argument("--verify", metavar="PACK.basalt",
                    help="read PACK back against its source --checkpoint and report; writes nothing")
    ap.add_argument("--drafter", metavar="DIR", help="the DFlash 2 drafter to add")
    ap.add_argument("--vision-from", metavar="DIR", help="with a BF16 --checkpoint: the NVFP4 release whose vision tower to add")
    ap.add_argument("--name", help="the model's name in the pack")
    ap.add_argument("--max-part-gb", type=float, default=480, metavar="GB",
                    help="largest file of a pack, in GB of 10^9 bytes (default 480; Hugging Face takes 500): a pack over it "
                         "is cut at section boundaries into NAME-01.basalt, NAME-02.basalt, ...; one section over it is an error")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    if bool(a.out) == bool(a.verify):
        ap.error("give --out to build a pack or --verify to check one")
    if not a.max_part_gb > 0:
        ap.error("--max-part-gb must be above 0")
    for d in (a.checkpoint, a.drafter, a.vision_from):
        if d and not Path(d).is_dir():
            ap.error(f"missing input: {d}")
    kind = checkpoint_model_type(Path(a.checkpoint))
    if kind != "muse_glimmer":
        die(f"{a.checkpoint}: config.json names model type {kind!r}; this fork converts only Muse Glimmer ('muse_glimmer'). "
            f"Upstream Basalt converts other models: {UPSTREAM}")
    if a.verify:
        import verify_museglimmer as VM
        try:
            ok = VM.verify(a.verify, a.checkpoint, a.drafter, a.vision_from)
        except S.ConvertError as e:
            die(str(e))
        raise SystemExit(0 if ok else 1)
    global _PART_CUT
    _PART_CUT = (a.out, int(a.max_part_gb * 1e9))
    ModelWriter.section_limit = _PART_CUT[1]
    import checkpoint_museglimmer as MG
    MG.build(a, Job, fingerprint, die)


_PART_CUT: tuple[str, int] | None = None


def cut_into_parts() -> list[str]:
    """After a conversion: a pack over --max-part-gb is cut where it lies into NAME-01.basalt, NAME-02.basalt, ..."""
    if _PART_CUT is None or not Path(_PART_CUT[0]).is_file() or Path(_PART_CUT[0]).stat().st_size <= _PART_CUT[1]:
        return []
    import model_file as M
    try:
        files = M.split_in_place(_PART_CUT[0], _PART_CUT[1])
        M.ModelFile(files[0])
    except (ValueError, OSError) as e:
        die(f"{_PART_CUT[0]}: {e}")
    for f in files:
        print(f"part {f}  {Path(f).stat().st_size} bytes")
    return files


if __name__ == "__main__":
    main()
    cut_into_parts()
