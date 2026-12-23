"""The metadata a pack takes from a checkpoint's own files: the model card's front matter and the tokenizer as GGUF keys."""
from __future__ import annotations

import json
import pathlib

import model_sections as S
from checkpoint_file import Checkpoint, f32  # noqa: F401

UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4


def front_matter(readme: pathlib.Path) -> dict:
    """The simple `key: value` / `key:\\n- item` YAML block at the top of a model card."""
    out, key = {}, None
    if not readme.is_file():
        return out
    lines = readme.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("- ") and key:
            out.setdefault(key, []).append(line[2:].strip())
        elif ":" in line:
            key, v = (s.strip() for s in line.split(":", 1))
            if v:
                out[key] = v
    return out


def tokenizer_kv(ck: Checkpoint, pre_name: str, split: str, n_vocab: int | None = None) -> dict:
    """The tokenizer as GGUF metadata (llama.cpp's gpt2 conversion): ids without a token become `[PADn]` (unused),
    added tokens are control tokens when marked special or written `<|...|>`, other added tokens user-defined.
    `pre_name` is the pre-tokenizer the engine runs, `split` the one regex the checkpoint's tokenizer.json must carry
    for it; `n_vocab` the ids kept (default the config's vocab_size)."""
    d = ck.dir
    n_vocab = int(ck.text["vocab_size"]) if n_vocab is None else int(n_vocab)
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: a {model.get('type')} model; only byte-level BPE is converted")
    pre = tj.get("pre_tokenizer") or {}
    splits = [p.get("pattern", {}).get("Regex") for p in pre.get("pretokenizers", []) if p.get("type") == "Split"]
    if splits != [split]:
        raise S.ConvertError(f"tokenizer.json: the pre-tokenizer is not the {pre_name} split")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            special = added[i].get("special") or (t.startswith("<|") and t.endswith("|>"))
            types.append(CONTROL if special else USER_DEFINED)
        else:
            types.append(NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre_name, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    eos, pad = token_id("eos_token"), token_id("pad_token")
    bos = token_id("bos_token")
    if bos is None:
        bos = gen.get("bos_token_id", ck.text.get("bos_token_id"))
    for k, v in (("eos", eos), ("padding", pad), ("bos", bos)):
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tpl = d / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if template:
        kv["tokenizer.chat_template"] = template
    return kv
