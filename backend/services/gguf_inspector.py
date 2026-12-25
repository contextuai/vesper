"""
Pure-Python GGUF Binary Header Inspector (SPEC-34).

Reads GGUF v2/v3 binary headers to extract model metadata without loading tensor
weights into memory:
- ``general.architecture`` (e.g. ``"llama"``, ``"qwen2"``, ``"gemma3"``)
- ``general.name``
- ``general.file_type``
- ``<arch>.context_length`` (e.g. 32768, 131072, 262144)
- ``tokenizer.chat_template``
- ``supports_tools`` (auto-detected from chat_template mentioning ``tool_call`` or ``tools``)
- ``quantization`` (inferred from ``file_type`` or filename)
"""

from __future__ import annotations

import io
import logging
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Union

logger = logging.getLogger(__name__)

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<B", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

_FILE_TYPE_TO_QUANT = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
}

_QUANT_REGEX = re.compile(
    r"(MXFP4|NVFP4|TQ[1-2]_[0-9]|IQ[1-4]_[A-Z0-9_]+|Q[2-8]_[A-Z0-9_]+|Q[2-8]_K|INT4|BF16|FP16|FP8|F16|F32)",
    re.IGNORECASE,
)


def infer_quantization_from_filename(filename: str) -> str:
    """Extract quantization tag (e.g. ``Q4_K_M``, ``Q8_0``) from a filename."""
    m = _QUANT_REGEX.search(filename or "")
    if m:
        return m.group(1).upper()
    return "Unknown"


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    data = stream.read(n)
    if len(data) < n:
        raise EOFError("Unexpected EOF while reading GGUF header")
    return data


def _read_string(stream: BinaryIO, max_len: int = 256 * 1024) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    if length > max_len:
        # Skip overly large string
        stream.seek(length, io.SEEK_CUR)
        return ""
    raw = _read_exact(stream, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(stream: BinaryIO, val_type: int) -> Any:
    if val_type in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[val_type]
        (val,) = struct.unpack(fmt, _read_exact(stream, size))
        if val_type == GGUF_TYPE_BOOL:
            return bool(val)
        return val

    if val_type == GGUF_TYPE_STRING:
        return _read_string(stream)

    if val_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        # Skip huge arrays (e.g. tokenizer token tables) to keep inspection instantaneous
        if elem_type in _SCALAR_FORMATS:
            _, elem_size = _SCALAR_FORMATS[elem_type]
            if count > 64:
                stream.seek(count * elem_size, io.SEEK_CUR)
                return f"<array[{count}]>"
            return [_read_value(stream, elem_type) for _ in range(count)]
        elif elem_type == GGUF_TYPE_STRING:
            if count > 32:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(stream, 8))
                    stream.seek(slen, io.SEEK_CUR)
                return f"<string_array[{count}]>"
            return [_read_string(stream) for _ in range(count)]
        else:
            raise ValueError(f"Unsupported nested array type: {elem_type}")

    raise ValueError(f"Unknown GGUF value type: {val_type}")


def _extract_arch_int(
    kv: Dict[str, Any],
    arch: str,
    suffix: str,
    default: int = 0,
) -> int:
    """Extract a positive integer ``<arch>.<suffix>`` (or any ``*.<suffix>``) from GGUF KV."""
    val = kv.get(f"{arch}.{suffix}")
    if not (isinstance(val, int) and not isinstance(val, bool) and val > 0):
        val = None
        dot_suffix = f".{suffix}"
        for k, v in kv.items():
            if (
                k.endswith(dot_suffix)
                and isinstance(v, int)
                and not isinstance(v, bool)
                and v > 0
            ):
                val = v
                break
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else default


def _read_tensor_names(
    stream: BinaryIO,
    tensor_count: int,
    version: int,
    max_tensors: int = 64,
) -> List[str]:
    """Read tensor names from the GGUF tensor info table (must be positioned right after KVs)."""
    names: List[str] = []
    limit = min(int(tensor_count), max_tensors)
    dim_size = 4 if version == 1 else 8
    for _ in range(limit):
        try:
            tname = _read_string(stream, max_len=4096)
            (n_dims,) = struct.unpack("<I", _read_exact(stream, 4))
            if n_dims > 16:
                break
            # Skip n_dims * uint64/uint32 shape + uint32 ggml_type + uint64 data offset
            stream.seek(int(n_dims) * dim_size + 4 + 8, io.SEEK_CUR)
            if tname:
                names.append(tname)
        except (EOFError, ValueError, struct.error):
            break
    return names


def inspect_gguf_stream(
    stream: BinaryIO,
    filename: Optional[str] = None,
    max_kv_pairs: int = 512,
) -> Dict[str, Any]:
    """Parse GGUF header metadata from a binary stream."""
    magic = stream.read(4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Not a valid GGUF file (magic={magic!r})")

    (version,) = struct.unpack("<I", _read_exact(stream, 4))
    if version not in (1, 2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")

    if version == 1:
        tensor_count, kv_count = struct.unpack("<II", _read_exact(stream, 8))
    else:
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(stream, 16))

    kv: Dict[str, Any] = {}
    limit = min(int(kv_count), max_kv_pairs)
    kv_fully_read = int(kv_count) <= max_kv_pairs
    for _ in range(limit):
        try:
            key = _read_string(stream, max_len=4096)
            (vtype,) = struct.unpack("<I", _read_exact(stream, 4))
            val = _read_value(stream, vtype)
            if key:
                kv[key] = val
        except (EOFError, ValueError, struct.error):
            kv_fully_read = False
            break

    tensor_names: List[str] = []
    if kv_fully_read and 0 < int(tensor_count) <= 64:
        tensor_names = _read_tensor_names(stream, int(tensor_count), version)

    arch = str(kv.get("general.architecture") or "unknown").strip()
    name = str(kv.get("general.name") or "").strip()
    file_type = kv.get("general.file_type")

    # Find context length and structural MoE / MTP / PLE metadata: check <arch>.* or any *.* key
    context_length = _extract_arch_int(kv, arch, "context_length", default=4096)
    block_count = _extract_arch_int(kv, arch, "block_count", default=0)
    expert_count = _extract_arch_int(kv, arch, "expert_count", default=0)
    expert_used_count = _extract_arch_int(kv, arch, "expert_used_count", default=0)
    nextn_predict_layers = _extract_arch_int(kv, arch, "nextn_predict_layers", default=0)
    embedding_length_per_layer_input = _extract_arch_int(
        kv, arch, "embedding_length_per_layer_input", default=0
    )
    ple_layers = kv.get(f"{arch}.ple.layers")
    has_ple_config = bool(
        embedding_length_per_layer_input > 0
        or (isinstance(ple_layers, list) and len(ple_layers) > 0)
    )
    raw_split_no = kv.get("split.no")
    split_no = (
        int(raw_split_no)
        if isinstance(raw_split_no, int) and not isinstance(raw_split_no, bool)
        else None
    )
    raw_split_count = kv.get("split.count")
    split_count = (
        int(raw_split_count)
        if isinstance(raw_split_count, int) and not isinstance(raw_split_count, bool) and raw_split_count > 0
        else 1
    )
    is_moe = bool(expert_count > 1)
    has_mtp = bool(nextn_predict_layers > 0)
    active_param_ratio = (
        round(min(1.0, (expert_used_count / expert_count) + 0.08), 3)
        if is_moe and expert_used_count > 0
        else 1.0
    )

    chat_template = str(kv.get("tokenizer.chat_template") or "")
    tmpl_lower = chat_template.lower()
    supports_tools = bool(
        "tool_call" in tmpl_lower
        or "tools" in tmpl_lower
        or "<|python_tag|>" in tmpl_lower
        or "[available_tools]" in tmpl_lower
    )

    supports_thinking = bool(
        "<think>" in tmpl_lower
        or "thinking" in tmpl_lower
        or "reasoning" in (filename or "").lower()
        or "r1" in (filename or "").lower()
    )

    quantization = _FILE_TYPE_TO_QUANT.get(file_type) if isinstance(file_type, int) else None
    if not quantization or quantization == "Unknown":
        quantization = infer_quantization_from_filename(filename or name)

    return {
        "valid": True,
        "version": version,
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "architecture": arch,
        "name": name or (Path(filename).stem if filename else "Custom GGUF"),
        "file_type": file_type,
        "quantization": quantization,
        "context_length": context_length,
        "block_count": block_count,
        "expert_count": expert_count,
        "expert_used_count": expert_used_count,
        "is_moe": is_moe,
        "has_mtp": has_mtp,
        "nextn_predict_layers": nextn_predict_layers,
        "embedding_length_per_layer_input": embedding_length_per_layer_input,
        "has_ple_config": has_ple_config,
        "split_no": split_no,
        "split_count": split_count,
        "tensor_names": tensor_names,
        "active_param_ratio": active_param_ratio,
        "chat_template": chat_template,
        "supports_tools": supports_tools,
        "supports_thinking": supports_thinking,
        "raw_kv": kv,
    }


def inspect_gguf_bytes(data: bytes, filename: Optional[str] = None) -> Dict[str, Any]:
    """Inspect a GGUF header from an in-memory bytes buffer."""
    return inspect_gguf_stream(io.BytesIO(data), filename=filename)


_SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_TRAILING_QUANT_RE = re.compile(
    r"[-_.](?:UD[-_])?(?:MXFP4|NVFP4|IQ[1-4]_[A-Z0-9_]+|Q[2-8]_[A-Z0-9_]+|Q[2-8]|BF16|FP16|FP8|F16|F32)$",
    re.IGNORECASE,
)
_VENDOR_PREFIXES_NORM = ("google-", "meta-llama-", "microsoft-", "qwen-", "mistralai-")
_GENERIC_MMPROJ_BASES = {"", "model", "vision", "projector", "clip"}


def _normalize_gguf_base(stem: str) -> str:
    """Normalize a GGUF stem by stripping shard, quant, and vendor prefixes."""
    s = _SHARD_SUFFIX_RE.sub("", (stem or "").strip().lower())
    while True:
        stripped = _TRAILING_QUANT_RE.sub("", s)
        if stripped == s:
            break
        s = stripped
    norm = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    for prefix in _VENDOR_PREFIXES_NORM:
        if norm.startswith(prefix):
            norm = norm[len(prefix):]
            break
    return norm


def _normalize_mmproj_base(stem: str) -> str:
    """Extract the model family/stem portion from an mmproj filename stem."""
    s = (stem or "").strip().lower()
    s = re.sub(r"(?:^|[-_.])mmproj(?:[-_.]|$)", "-", s)
    return _normalize_gguf_base(s)


def resolve_local_mmproj_filename(model_filename: str, mmproj_filename: str) -> str:
    """Return a collision-safe local filename for a companion ``mmproj`` file.

    If ``mmproj_filename`` is already model-specific (e.g.
    ``mmproj-vision-demo-f16.gguf``), its basename is kept as-is.
    If it is generic (e.g. ``mmproj-F16.gguf``), it is prefixed with the
    normalized base name of ``model_filename`` (e.g.
    ``qwen4-35b-a3b-mmproj-F16.gguf``) so multiple vision models can coexist
    in the same models directory without overwriting each other.
    """
    raw_name = Path(str(mmproj_filename or "").replace("\\", "/").strip()).name
    if not raw_name:
        return ""
    cand_base = _normalize_mmproj_base(Path(raw_name).stem)
    if cand_base not in _GENERIC_MMPROJ_BASES:
        return raw_name
    model_base = _normalize_gguf_base(
        Path(str(model_filename or "").replace("\\", "/").strip()).stem
    )
    if model_base:
        return f"{model_base}-{raw_name}"
    return raw_name


def find_matching_mmproj(
    model_path: Union[str, Path],
    mmproj_filename: Optional[str] = None,
) -> Optional[str]:
    """Resolve a companion ``mmproj`` projector strictly by metadata or normalized stem.

    Never falls back blindly to ``candidates[0]``.
    """
    try:
        p = Path(model_path)
        parent = p.parent
        if not parent.is_dir():
            return None

        explicit_name: Optional[str] = None
        if mmproj_filename:
            explicit_name = Path(str(mmproj_filename).replace("\\", "/").strip()).name
            if not explicit_name:
                return None
            scoped_name = resolve_local_mmproj_filename(p.name, explicit_name)
            if scoped_name:
                scoped_path = parent / scoped_name
                if scoped_path.is_file():
                    return str(scoped_path)
            # If the caller named a model-specific projector file, do not fall back
            # to a different projector file on disk.
            if _normalize_mmproj_base(Path(explicit_name).stem) not in _GENERIC_MMPROJ_BASES:
                return None

        candidates = sorted(
            f
            for f in parent.iterdir()
            if f.is_file() and "mmproj" in f.name.lower() and f.name.lower().endswith(".gguf")
        )
        model_base = _normalize_gguf_base(p.stem)
        if candidates and model_base:
            for cand in candidates:
                cand_base = _normalize_mmproj_base(cand.stem)
                if cand_base in _GENERIC_MMPROJ_BASES:
                    continue
                if model_base == cand_base or model_base.startswith(f"{cand_base}-"):
                    return str(cand)

        if explicit_name:
            explicit_path = parent / explicit_name
            if explicit_path.is_file():
                return str(explicit_path)
    except Exception:
        return None
    return None


_SPLIT_FILE_RE = re.compile(r"^(.+?)-(\d{5})-of-(\d{5})$", re.IGNORECASE)


def _discover_split_shards(file_path: Path) -> Tuple[Optional[str], int, int, List[Tuple[int, Path]]]:
    """Return ``(prefix, this_idx, expected_count, sorted_shards)`` for split GGUFs."""
    m = _SPLIT_FILE_RE.match(file_path.stem)
    if not m:
        return None, 1, 1, [(1, file_path)]
    prefix, idx_str, total_str = m.group(1), m.group(2), m.group(3)
    this_idx = int(idx_str)
    expected_count = int(total_str)
    if expected_count < 2 or not file_path.parent.is_dir():
        return prefix, this_idx, 1, [(this_idx, file_path)]

    shards: List[Tuple[int, Path]] = []
    prefix_low = prefix.lower()
    for entry in file_path.parent.iterdir():
        if not entry.is_file() or not entry.name.lower().endswith(".gguf"):
            continue
        sm = _SPLIT_FILE_RE.match(entry.stem)
        if not sm:
            continue
        if sm.group(1).lower() == prefix_low and int(sm.group(3)) == expected_count:
            shards.append((int(sm.group(2)), entry))
    shards.sort(key=lambda item: item[0])
    if not shards:
        shards = [(this_idx, file_path)]
    return prefix, this_idx, expected_count, shards


def _is_lazy_ple_shard_info(
    primary_info: Dict[str, Any],
    shard_info: Dict[str, Any],
    shard_idx: int,
) -> bool:
    """Detect secondary PLE shards (e.g. Qwen4-35B-A3B Shard 2 ``per_layer_token_embd.weight``)
    kept lazy on SSD via mmap/direct I/O rather than GPU/RAM-resident trunk weights."""
    if shard_idx < 2 and (shard_info.get("split_no") or 0) < 1:
        return False
    arch = str(primary_info.get("architecture") or "").strip().lower()
    has_ple_meta = arch.startswith("qwen4") or bool(primary_info.get("has_ple_config"))
    if not has_ple_meta:
        return False
    tensors = shard_info.get("tensor_names") or []
    return bool(tensors) and all("per_layer_token_embd" in t for t in tensors)


def inspect_gguf_file(
    file_path: Union[str, Path],
    mmproj_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect a local ``.gguf`` file (and sibling split shards, if present) on disk."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {file_path}")
    with open(p, "rb") as fh:
        info = inspect_gguf_stream(fh, filename=p.name)

    _, this_idx, _, shards = _discover_split_shards(p)
    # If caller pointed at Shard 2+, prefer Shard 1's canonical trunk metadata when present
    if this_idx > 1 and shards and shards[0][0] == 1 and shards[0][1] != p:
        try:
            with open(shards[0][1], "rb") as fh1:
                info = inspect_gguf_stream(fh1, filename=shards[0][1].name)
        except Exception:
            pass

    total_bytes = 0
    lazy_ple_bytes = 0
    for shard_idx, shard_path in shards:
        try:
            sz = shard_path.stat().st_size
        except OSError:
            continue
        total_bytes += sz
        if shard_idx >= 2:
            try:
                with open(shard_path, "rb") as sfh:
                    shard_info = inspect_gguf_stream(sfh, filename=shard_path.name)
                if _is_lazy_ple_shard_info(info, shard_info, shard_idx):
                    lazy_ple_bytes += sz
            except Exception:
                pass

    if total_bytes <= 0:
        try:
            total_bytes = p.stat().st_size
        except OSError:
            total_bytes = 0

    resident_bytes = max(0, total_bytes - lazy_ple_bytes)
    info["shard_count"] = max(1, len(shards))
    info["total_size_gb"] = round(total_bytes / (1024 ** 3), 3)
    info["lazy_ple_gb"] = round(lazy_ple_bytes / (1024 ** 3), 3)
    info["resident_size_gb"] = round(resident_bytes / (1024 ** 3), 3)
    info["has_lazy_ple"] = bool(lazy_ple_bytes > 0)

    mmproj_path = find_matching_mmproj(p, mmproj_filename=mmproj_filename)
    info["has_mmproj"] = bool(mmproj_path)
    info["mmproj_path"] = mmproj_path
    info["mmproj_filename"] = Path(mmproj_path).name if mmproj_path else None
    return info
