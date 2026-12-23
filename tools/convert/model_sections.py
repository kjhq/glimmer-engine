"""What the checkpoint readers and the pack writer share: the conversion error, a pack's staging file, the safetensors
header. Needs numpy.
"""
from __future__ import annotations

import json
import os
import pathlib
import struct
import sys
from uuid import uuid4

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from model_file import ModelWriter  # noqa: E402
from quant_codecs import _bf16_to_f32, fp8_e4m3_table  # noqa: E402,F401


class ConvertError(Exception):
    """An input that cannot be converted; the message says why."""


def stage_pack(out: pathlib.Path) -> tuple[pathlib.Path, ModelWriter]:
    """Give each converter its own staging file on the output filesystem."""
    partial = out.with_name(f".{out.name}.{uuid4().hex}.partial")
    try:
        return partial, ModelWriter(str(partial), exclusive=True)
    except FileExistsError:
        raise                                  # this file belongs to someone else
    except OSError:
        partial.unlink(missing_ok=True)
        raise


def publish_pack(partial: pathlib.Path, out: pathlib.Path, force: bool) -> None:
    """Publish a complete pack atomically and respect --force even when another writer finished first."""
    try:
        if force:
            os.replace(partial, out)
        elif os.name == "nt":
            os.rename(partial, out)             # Windows refuses to replace an existing destination
        else:
            os.link(partial, out)               # create the destination name only if it is still absent
    except FileExistsError:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)") from None
    finally:
        partial.unlink(missing_ok=True)


def read_safetensors_header(path):
    """(header, offset of the data) of a safetensors file; refuses a file shorter than its header says."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ConvertError(f"{path}: too short for a safetensors header")
        n = struct.unpack("<Q", raw)[0]
        if 8 + n > size:
            raise ConvertError(f"{path}: truncated, the header alone ({n} bytes) is past the end of the file")
        head = json.loads(f.read(n))
    end = 0
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        if not 0 <= a <= b:
            raise ConvertError(f"{path}: {k} has bad data offsets {a}..{b}")
        end = max(end, b)
    if 8 + n + end > size:
        raise ConvertError(f"{path}: truncated, its header covers {8 + n + end} bytes but the file has {size}")
    return head, 8 + n
