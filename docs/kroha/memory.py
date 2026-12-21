"""The memory bank: an append-only file of 16-byte codes plus an optional text payload.

Everything the agent knows lives in three files:
    codes.bin    n * m bytes   (the searchable index, 16 bytes per document)
    meta.jsonl   small records (source, offsets, timestamp)
    payload.bin  zlib-compressed texts (optional: can be dropped and refetched)
"""

from __future__ import annotations

import json
import time
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np


class MemoryBank:
    def __init__(self, root: str | Path, m: int = 16, keep_payload: bool = True, cache_size: int = 64):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.m = m
        self.keep_payload = keep_payload
        self.cache_size = cache_size
        self.codes = np.zeros((0, m), dtype=np.uint8)
        self.meta: list[dict] = []
        self._cache: OrderedDict[int, str] = OrderedDict()
        self._codes_fh = None
        self._payload_fh = None

    # ---------------------------------------------------------------- writing
    def append(self, codes: np.ndarray, metas: list[dict], texts: list[str]) -> None:
        if self._codes_fh is None:
            self._codes_fh = open(self.root / "codes.bin", "ab")
        self._codes_fh.write(np.ascontiguousarray(codes, dtype=np.uint8).tobytes())
        self._codes_fh.flush()
        self.codes = np.vstack([self.codes, codes])

        if self.keep_payload:
            if self._payload_fh is None:
                self._payload_fh = open(self.root / "payload.bin", "ab")
            offset = self._payload_fh.tell()
            blob = b"".join(zlib.compress(t.encode("utf-8"), 9) for t in texts)
            self._payload_fh.write(blob)
            self._payload_fh.flush()
            for meta, text in zip(metas, texts):
                meta["off"] = offset
                meta["len"] = len(zlib.compress(text.encode("utf-8"), 9))
                offset += meta["len"]
        else:
            for meta in metas:
                meta["off"] = -1
                meta["len"] = 0

        with open(self.root / "meta.jsonl", "a", encoding="utf-8") as fh:
            for meta in metas:
                fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self.meta.extend(metas)

    def rewrite_codes(self, codes: np.ndarray) -> None:
        """Replace the whole index, used after refitting the quantiser."""
        self.flush()
        if len(codes) != len(self.meta):
            raise ValueError(f"codes {len(codes)} != documents {len(self.meta)}")
        (self.root / "codes.bin").write_bytes(np.ascontiguousarray(codes, dtype=np.uint8).tobytes())
        self.codes = np.ascontiguousarray(codes, dtype=np.uint8)

    def flush(self) -> None:
        for fh in (self._codes_fh, self._payload_fh):
            if fh is not None:
                fh.close()
        self._codes_fh = self._payload_fh = None

    # ---------------------------------------------------------------- reading
    def load(self) -> "MemoryBank":
        codes_path = self.root / "codes.bin"
        if codes_path.exists():
            raw = codes_path.read_bytes()
            self.codes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, self.m)
        meta_path = self.root / "meta.jsonl"
        if meta_path.exists():
            self.meta = [
                json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line
            ]
        if any(m.get("off", -1) >= 0 for m in self.meta) and not (self.root / "payload.bin").exists():
            self.keep_payload = False
        return self

    def get_text(self, idx: int) -> str | None:
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        meta = self.meta[idx]
        if meta.get("off", -1) < 0 or not self.keep_payload:
            return None
        if not (self.root / "payload.bin").exists():
            return None
        with open(self.root / "payload.bin", "rb") as fh:
            fh.seek(meta["off"])
            text = zlib.decompress(fh.read(meta["len"])).decode("utf-8")
        self._cache[idx] = text
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return text

    def drop_payload(self) -> int:
        """Delete the text payload: only codes survive, texts are refetched on demand."""
        path = self.root / "payload.bin"
        freed = path.stat().st_size if path.exists() else 0
        if path.exists():
            path.unlink()
        self.keep_payload = False
        self._cache.clear()
        for meta in self.meta:
            meta["off"] = -1
        meta_path = self.root / "meta.jsonl"
        if meta_path.exists():
            with open(meta_path, "w", encoding="utf-8") as fh:
                for meta in self.meta:
                    fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        return freed

    def sizes(self) -> dict[str, int]:
        out = {}
        for name in ("codes.bin", "meta.jsonl", "payload.bin"):
            p = self.root / name
            out[name] = p.stat().st_size if p.exists() else 0
        return out

    def __len__(self) -> int:
        return len(self.meta)

    def __repr__(self) -> str:
        return f"MemoryBank(docs={len(self)}, bytes/doc={self.m}, keep_payload={self.keep_payload})"


def now() -> float:
    return time.time()
