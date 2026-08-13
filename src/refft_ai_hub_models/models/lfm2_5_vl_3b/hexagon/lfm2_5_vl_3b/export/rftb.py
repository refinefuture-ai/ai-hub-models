# RFTB container format (version 1), little-endian.
# Vendored from refft/tools/rftb/format.py so export.sh can pack a
# single-file .refft without the refft source tree on PYTHONPATH.
#
# Container is scheme-agnostic. Runner selection uses general.scheme.
# Extension for files and directories is .refft (use magic / layout to distinguish).
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

MAGIC = b"RFTB"
VERSION = 1
HEADER_SIZE = 80
ALIGNMENT = 64
FLAG_SHA256 = 1 << 0

# Container identity (not a payload scheme).
CONTAINER_NAME = "rftb"
# Legacy pack magic; still accepted on read.
LEGACY_MAGIC_NAME = "refft.serving.bundle"

# ---------------------------------------------------------------------------
# Schemes — runner dispatch keys (stable strings)
# ---------------------------------------------------------------------------
SCHEME_HEXAGON_SERVING_V1 = "hexagon.serving.v1"
# Reserved for future packers / runners (not product in this binary yet):
SCHEME_SAFETENSORS_V1 = "weights.safetensors.v1"
SCHEME_GGUF_V1 = "weights.gguf.v1"
SCHEME_PYTORCH_V1 = "weights.pytorch.v1"

KNOWN_SCHEMES = (
    SCHEME_HEXAGON_SERVING_V1,
    SCHEME_SAFETENSORS_V1,
    SCHEME_GGUF_V1,
    SCHEME_PYTORCH_V1,
)

# Value types
VT_BOOL = 0
VT_U32 = 1
VT_U64 = 2
VT_I32 = 3
VT_F32 = 4
VT_STRING = 5
VT_JSON = 6

# Blob kinds (generic; scheme interprets names/payloads)
BK_MANIFEST = 1
BK_METADATA = 2
BK_WEIGHT_PAGE = 3
BK_PROGRAM = 4
BK_EMBED = 5
BK_NORMS = 6
BK_TOKENIZER = 7
BK_VISION = 8
BK_CHAT_TEMPLATE = 9
BK_OTHER = 10
# Weight-format payloads (future schemes may pack these as named blobs)
BK_SAFETENSORS = 11
BK_GGUF = 12
BK_PYTORCH = 13
BK_ONNX = 14

BLOB_KIND_NAMES = {
    BK_MANIFEST: "manifest",
    BK_METADATA: "metadata",
    BK_WEIGHT_PAGE: "weight_page",
    BK_PROGRAM: "program",
    BK_EMBED: "embed",
    BK_NORMS: "norms",
    BK_TOKENIZER: "tokenizer",
    BK_VISION: "vision",
    BK_CHAT_TEMPLATE: "chat_template",
    BK_OTHER: "other",
    BK_SAFETENSORS: "safetensors",
    BK_GGUF: "gguf",
    BK_PYTORCH: "pytorch",
    BK_ONNX: "onnx",
}


def align_up(n: int, a: int = ALIGNMENT) -> int:
    return (n + a - 1) // a * a


def guess_blob_kind(rel: str) -> int:
    name = rel.replace("\\", "/")
    base = os.path.basename(name)
    lower = base.lower()
    if base == "serving_manifest.json":
        return BK_MANIFEST
    if base == "metadata.json":
        return BK_METADATA
    if base.startswith("page_") and base.endswith(".bin"):
        return BK_WEIGHT_PAGE
    if name.startswith("programs/") or "/programs/" in name:
        return BK_PROGRAM
    if base == "embed_f16.bin":
        return BK_EMBED
    if base == "norms_f16.bin":
        return BK_NORMS
    if base == "tokenizer.json":
        return BK_TOKENIZER
    # Must keep the logical name tokenizer_config.json. Tagging it
    # BK_CHAT_TEMPLATE made hexagon.serving.v1 stage a 0-byte file on
    # android-v81 (dev691) → "byte_level_tokenizer requires tokenizer_config.json".
    if base == "tokenizer_config.json":
        return BK_OTHER
    if base == "chat_template.json":
        return BK_CHAT_TEMPLATE
    if lower.endswith(".safetensors"):
        return BK_SAFETENSORS
    if lower.endswith(".gguf"):
        return BK_GGUF
    if lower.endswith((".pt", ".pth", ".bin")) and "page_" not in base:
        # .bin alone is ambiguous; only tag pytorch when extension is pt/pth
        if lower.endswith((".pt", ".pth")):
            return BK_PYTORCH
    if lower.endswith(".onnx"):
        return BK_ONNX
    if base.startswith("vision_") or "vision" in name:
        return BK_VISION
    return BK_OTHER


def resolve_scheme_from_kv(kv_get) -> str:
    """Resolve runner scheme from archive KV (callable key -> value)."""
    scheme = kv_get("general.scheme")
    if isinstance(scheme, str) and scheme:
        return scheme
    # Legacy packs: serving.format / magic_name imply hexagon serving.
    fmt = kv_get("serving.format")
    if fmt == "refft.hexagon.serving.v1":
        return SCHEME_HEXAGON_SERVING_V1
    magic = kv_get("general.magic_name")
    if magic == LEGACY_MAGIC_NAME:
        return SCHEME_HEXAGON_SERVING_V1
    return ""


@dataclass
class KvEntry:
    key: str
    type: int
    value: Any


@dataclass
class BlobEntry:
    name: str
    kind: int
    offset: int = 0
    size: int = 0
    sha256: Optional[bytes] = None
    data: bytes = b""
    src_path: Optional[str] = None


@dataclass
class RftbArchive:
    version: int = VERSION
    flags: int = 0
    alignment: int = ALIGNMENT
    kv: List[KvEntry] = field(default_factory=list)
    blobs: List[BlobEntry] = field(default_factory=list)

    def kv_get(self, key: str) -> Optional[Any]:
        for e in self.kv:
            if e.key == key:
                return e.value
        return None


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<I", len(b))
    buf += b


def _read_str(data: memoryview, off: int) -> Tuple[str, int]:
    (n,) = struct.unpack_from("<I", data, off)
    off += 4
    s = bytes(data[off : off + n]).decode("utf-8")
    return s, off + n


def _write_kv(buf: bytearray, e: KvEntry) -> None:
    _write_str(buf, e.key)
    buf += struct.pack("<I", e.type)
    if e.type == VT_BOOL:
        buf += struct.pack("<B", 1 if e.value else 0)
    elif e.type == VT_U32:
        buf += struct.pack("<I", int(e.value) & 0xFFFFFFFF)
    elif e.type == VT_U64:
        buf += struct.pack("<Q", int(e.value) & 0xFFFFFFFFFFFFFFFF)
    elif e.type == VT_I32:
        buf += struct.pack("<i", int(e.value))
    elif e.type == VT_F32:
        buf += struct.pack("<f", float(e.value))
    elif e.type in (VT_STRING, VT_JSON):
        raw = e.value if isinstance(e.value, (bytes, bytearray)) else str(e.value).encode("utf-8")
        if e.type == VT_JSON and not isinstance(e.value, (bytes, bytearray)):
            if not isinstance(e.value, str):
                raw = json.dumps(e.value, separators=(",", ":")).encode("utf-8")
            else:
                raw = e.value.encode("utf-8")
        buf += struct.pack("<I", len(raw))
        buf += raw
    else:
        raise ValueError(f"unsupported kv type {e.type}")


def _read_kv(data: memoryview, off: int) -> Tuple[KvEntry, int]:
    key, off = _read_str(data, off)
    (typ,) = struct.unpack_from("<I", data, off)
    off += 4
    if typ == VT_BOOL:
        (v,) = struct.unpack_from("<B", data, off)
        off += 1
        return KvEntry(key, typ, bool(v)), off
    if typ == VT_U32:
        (v,) = struct.unpack_from("<I", data, off)
        off += 4
        return KvEntry(key, typ, v), off
    if typ == VT_U64:
        (v,) = struct.unpack_from("<Q", data, off)
        off += 8
        return KvEntry(key, typ, v), off
    if typ == VT_I32:
        (v,) = struct.unpack_from("<i", data, off)
        off += 4
        return KvEntry(key, typ, v), off
    if typ == VT_F32:
        (v,) = struct.unpack_from("<f", data, off)
        off += 4
        return KvEntry(key, typ, v), off
    if typ in (VT_STRING, VT_JSON):
        (n,) = struct.unpack_from("<I", data, off)
        off += 4
        raw = bytes(data[off : off + n])
        off += n
        s = raw.decode("utf-8")
        if typ == VT_JSON:
            try:
                return KvEntry(key, typ, json.loads(s)), off
            except json.JSONDecodeError:
                return KvEntry(key, typ, s), off
        return KvEntry(key, typ, s), off
    raise ValueError(f"unsupported kv type {typ} at key={key}")


def collect_dir_files(root: Path) -> List[Tuple[str, Path]]:
    root = root.resolve()
    out: List[Tuple[str, Path]] = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            rel = p.relative_to(root).as_posix()
            out.append((rel, p))
    out.sort(key=lambda x: x[0])
    return out


def pack_directory(
    root: Union[str, Path],
    out_path: Union[str, Path],
    *,
    with_sha256: bool = True,
    name: Optional[str] = None,
    scheme: Optional[str] = None,
) -> RftbArchive:
    """Pack a directory into an RFTB .refft file.

    Default scheme is hexagon.serving.v1 (requires serving_manifest + metadata).
    Future schemes may pack safetensors/gguf/pt trees with the same container.
    """
    root = Path(root)
    resolved_scheme = scheme or SCHEME_HEXAGON_SERVING_V1

    if resolved_scheme == SCHEME_HEXAGON_SERVING_V1:
        if not (root / "serving_manifest.json").is_file():
            raise FileNotFoundError(f"missing serving_manifest.json under {root}")
        if not (root / "metadata.json").is_file():
            raise FileNotFoundError(f"missing metadata.json under {root}")
        man = json.loads((root / "serving_manifest.json").read_text(encoding="utf-8"))
        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        task = man.get("task") or (
            "conditional_lm"
            if man.get("generation_kind") == "conditional"
            else "causal_lm"
        )
        display = name or man.get("model") or root.name
        serving_kv = [
            KvEntry(
                "serving.format",
                VT_STRING,
                man.get("format", "refft.hexagon.serving.v1"),
            ),
            KvEntry(
                "serving.identity",
                VT_STRING,
                man.get("identity", "python_visa_modeling_only"),
            ),
            KvEntry("serving.backend", VT_STRING, man.get("backend", "hexagon")),
            KvEntry("serving.task", VT_STRING, task),
            KvEntry(
                "serving.generation_kind",
                VT_STRING,
                man.get("generation_kind", "causal"),
            ),
            KvEntry(
                "serving.has_vision",
                VT_BOOL,
                bool(man.get("has_vision", False)),
            ),
            KvEntry("serving.manifest_json", VT_JSON, man),
            KvEntry("serving.metadata_json", VT_JSON, meta),
        ]
    else:
        # Generic pack: any tree; scheme-specific validation is deferred to runner.
        if not root.is_dir():
            raise NotADirectoryError(str(root))
        display = name or root.name
        serving_kv = []
        man = None  # noqa: F841

    arch = RftbArchive(flags=FLAG_SHA256 if with_sha256 else 0)
    arch.kv = [
        # Container identity (scheme-agnostic).
        KvEntry("general.container", VT_STRING, CONTAINER_NAME),
        KvEntry("general.container_version", VT_U32, VERSION),
        KvEntry("general.scheme", VT_STRING, resolved_scheme),
        KvEntry("general.name", VT_STRING, display),
        # Backward-compatible alias for older readers.
        KvEntry("general.magic_name", VT_STRING, LEGACY_MAGIC_NAME),
    ] + serving_kv

    for rel, p in collect_dir_files(root):
        size, sha = _hash_file(p) if with_sha256 else (p.stat().st_size, None)
        arch.blobs.append(
            BlobEntry(
                name=rel,
                kind=guess_blob_kind(rel),
                size=size,
                sha256=sha,
                src_path=str(p),
            )
        )

    write_archive(arch, out_path)
    return arch


def _hash_file(path: Path, chunk: int = 8 << 20) -> Tuple[int, bytes]:
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
            n += len(buf)
    return n, h.digest()


def _copy_blob(dst, blob: BlobEntry, chunk: int = 8 << 20) -> None:
    if blob.src_path:
        with open(blob.src_path, "rb") as src:
            while True:
                buf = src.read(chunk)
                if not buf:
                    break
                dst.write(buf)
        return
    dst.write(blob.data)


def write_archive(arch: RftbArchive, out_path: Union[str, Path]) -> None:
    kv_buf = bytearray()
    for e in arch.kv:
        _write_kv(kv_buf, e)

    kv_offset = HEADER_SIZE
    blob_table_size = 0
    for b in arch.blobs:
        name_b = b.name.encode("utf-8")
        blob_table_size += 4 + len(name_b) + 4 + 8 + 8
        if arch.flags & FLAG_SHA256:
            blob_table_size += 32

    blob_table_off = align_up(kv_offset + len(kv_buf))
    data_offset = align_up(blob_table_off + blob_table_size)

    cursor = data_offset
    for b in arch.blobs:
        if b.src_path and b.size <= 0:
            b.size = Path(b.src_path).stat().st_size
        elif b.data and b.size <= 0:
            b.size = len(b.data)
        cursor = align_up(cursor)
        b.offset = cursor
        cursor += b.size
    total_size = cursor

    header = struct.pack(
        "<4sIIIIIQQQQ24s",
        MAGIC,
        arch.version,
        arch.flags,
        arch.alignment,
        len(arch.kv),
        len(arch.blobs),
        kv_offset,
        blob_table_off,
        data_offset,
        total_size,
        b"\x00" * 24,
    )
    assert len(header) == HEADER_SIZE

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        out.write(header)
        out.write(kv_buf)
        if out.tell() < blob_table_off:
            out.write(b"\x00" * (blob_table_off - out.tell()))
        for b in arch.blobs:
            name_b = b.name.encode("utf-8")
            out.write(struct.pack("<I", len(name_b)))
            out.write(name_b)
            out.write(struct.pack("<I", b.kind))
            out.write(struct.pack("<Q", b.offset))
            out.write(struct.pack("<Q", b.size))
            if arch.flags & FLAG_SHA256:
                out.write(b.sha256 or (b"\x00" * 32))
        if out.tell() < data_offset:
            out.write(b"\x00" * (data_offset - out.tell()))
        for b in arch.blobs:
            if out.tell() < b.offset:
                out.write(b"\x00" * (b.offset - out.tell()))
            _copy_blob(out, b)


def parse_archive(data: Union[bytes, memoryview, bytearray]) -> RftbArchive:
    mv = memoryview(data)
    if len(mv) < HEADER_SIZE:
        raise ValueError("file too small for RFTB header")
    magic, version, flags, alignment, kv_count, blob_count, kv_off, blob_off, data_off, total_size, _ = (
        struct.unpack_from("<4sIIIIIQQQQ24s", mv, 0)
    )
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}, want RFTB")
    if version > VERSION:
        raise ValueError(f"unsupported container version {version} (max {VERSION})")
    arch = RftbArchive(version=version, flags=flags, alignment=alignment)
    off = kv_off
    for _ in range(kv_count):
        e, off = _read_kv(mv, off)
        arch.kv.append(e)
    off = blob_off
    for _ in range(blob_count):
        name, off = _read_str(mv, off)
        (kind,) = struct.unpack_from("<I", mv, off)
        off += 4
        (boff,) = struct.unpack_from("<Q", mv, off)
        off += 8
        (bsz,) = struct.unpack_from("<Q", mv, off)
        off += 8
        sha = None
        if flags & FLAG_SHA256:
            sha = bytes(mv[off : off + 32])
            off += 32
        blob_data = bytes(mv[boff : boff + bsz])
        arch.blobs.append(
            BlobEntry(name=name, kind=kind, offset=boff, size=bsz, sha256=sha, data=blob_data)
        )
    return arch


def load_file(path: Union[str, Path]) -> RftbArchive:
    return parse_archive(Path(path).read_bytes())


def is_rftb_file(path: Union[str, Path]) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    with p.open("rb") as f:
        return f.read(4) == MAGIC


def extract_archive(arch: RftbArchive, out_dir: Union[str, Path]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for b in arch.blobs:
        dest = out_dir / b.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b.data)


def check_archive(arch: RftbArchive) -> List[str]:
    """Validate container + scheme-specific payload constraints."""
    errs: List[str] = []
    container = arch.kv_get("general.container")
    magic = arch.kv_get("general.magic_name")
    if container is None and magic is None:
        errs.append("missing general.container / general.magic_name")
    elif container is not None and container != CONTAINER_NAME:
        errs.append(
            f"unknown general.container={container!r} (want {CONTAINER_NAME!r})"
        )
    elif (
        container is None
        and magic is not None
        and magic != LEGACY_MAGIC_NAME
    ):
        errs.append(
            f"unknown general.magic_name={magic!r} "
            f"(want {LEGACY_MAGIC_NAME!r} or set general.container={CONTAINER_NAME!r})"
        )

    scheme = resolve_scheme_from_kv(arch.kv_get)
    if not scheme:
        errs.append(
            "cannot resolve general.scheme "
            "(set general.scheme or legacy serving.format)"
        )

    names = {b.name for b in arch.blobs}
    if scheme == SCHEME_HEXAGON_SERVING_V1:
        fmt_v = arch.kv_get("serving.format")
        if fmt_v is not None and fmt_v != "refft.hexagon.serving.v1":
            errs.append(
                "serving.format must be refft.hexagon.serving.v1 "
                "for scheme hexagon.serving.v1"
            )
        ident = arch.kv_get("serving.identity")
        if ident is not None and ident != "python_visa_modeling_only":
            errs.append("serving.identity must be python_visa_modeling_only")
        for req in ("serving_manifest.json", "metadata.json"):
            if req not in names:
                errs.append(f"missing blob {req}")
    elif scheme == SCHEME_SAFETENSORS_V1:
        if not any(
            b.kind == BK_SAFETENSORS or b.name.endswith(".safetensors")
            for b in arch.blobs
        ):
            errs.append(
                "weights.safetensors.v1 requires at least one .safetensors blob"
            )
    elif scheme == SCHEME_GGUF_V1:
        if not any(
            b.kind == BK_GGUF or b.name.endswith(".gguf") for b in arch.blobs
        ):
            errs.append("weights.gguf.v1 requires at least one .gguf blob")
    elif scheme == SCHEME_PYTORCH_V1:
        if not any(
            b.kind == BK_PYTORCH or b.name.endswith((".pt", ".pth"))
            for b in arch.blobs
        ):
            errs.append("weights.pytorch.v1 requires at least one .pt/.pth blob")
    # Unknown schemes: container-level checks only (forward-compatible).

    if arch.flags & FLAG_SHA256:
        for b in arch.blobs:
            if not b.sha256:
                continue
            if b.data:
                digest = hashlib.sha256(b.data).digest()
            elif b.src_path:
                _, digest = _hash_file(Path(b.src_path))
            else:
                continue
            if digest != b.sha256:
                errs.append(f"sha256 mismatch: {b.name}")
    return errs
