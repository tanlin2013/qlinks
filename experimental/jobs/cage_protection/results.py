"""Portable, pickle-free evidence tables and content hashes."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse


def array_hash(array) -> str:
    """Hash shape, dtype and canonical C-order bytes, including CSR structure."""
    digest = hashlib.sha256()
    if sparse.issparse(array):
        csr = array.tocsr(copy=True)
        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        digest.update(f"csr:{csr.shape}".encode())
        parts = (csr.indptr, csr.indices, csr.data)
    else:
        parts = (np.asarray(array),)
    for part in parts:
        if part.dtype.hasobject:
            raise TypeError("Object arrays have no portable byte representation")
        digest.update(f"{part.dtype.str}:{part.shape}:".encode())
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Unsupported evidence type {type(obj)}")


def encode(obj, *, indent=None) -> str:
    return json.dumps(obj, default=_json_default, allow_nan=False, indent=indent, sort_keys=True)


def _cell(value):
    if isinstance(value, (list, tuple, dict, np.ndarray, complex)):
        return encode(value)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError("Non-finite numerical result")
    return value


def _insert(mapping, key, value):
    if key in mapping:
        raise ValueError(f"Duplicate evidence key {key}")
    mapping[key] = value


class Results:
    """One run. Commit a snapshot after each completed stage."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.rows = defaultdict(list)
        self.arrays = {"kl_codes": {}, "witnesses": {}}
        self.meta = {}
        self.documents = {}
        self._pair_blocks = []

    def next_stage(self):
        """Isolate append-only stage output without copying the numerical arrays."""
        other = Results(self.directory)
        other.rows.update({k: list(v) for k, v in self.rows.items()})
        other.arrays = {k: dict(v) for k, v in self.arrays.items()}
        other.meta.update(self.meta)
        other.documents.update(self.documents)
        return other

    def row(self, table, **fields):
        self.rows[table].append(fields)

    def array(self, key, data):
        self._store("kl_codes", key, data)

    def witness(self, key, data, *, group="witnesses"):
        if group not in {"witnesses", "spin_witnesses"}:
            raise ValueError(f"Unknown witness group {group!r}")
        self.arrays.setdefault(group, {})
        self._store(group, key, data)

    def _store(self, group, key, data):
        value = np.asarray(data)
        if value.dtype.hasobject or not key or "/" in key:
            raise ValueError(f"Invalid NPZ entry {key!r}")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Non-finite array {key}")
        _insert(self.arrays[group], key, value.copy())

    def metadata(self, key, value):
        _insert(self.meta, key, value)

    def pair_block(self, labels, spectral, frobenius, spread, mixing):
        # Store packed vectors instead of a million per-product dictionaries.
        group = len(self.rows["kl_summary"])
        self._pair_blocks.append((group, labels, spectral, frobenius, spread, mixing))
        return group

    def _write_pairs(self):
        if not self._pair_blocks:
            return
        path = self.directory / "kl_pairs.csv"
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(
                    [
                        "group",
                        "model",
                        "case",
                        "length",
                        "left",
                        "right",
                        "spectral",
                        "frobenius",
                        "diagonal_spread",
                        "max_offdiagonal",
                    ]
                )
            for group, labels, *values in self._pair_blocks:
                row = self.rows["kl_summary"][group]
                prefix = (group, row["model"], row["case"], row["length"])
                for (a, b), *metrics in zip(product(labels, repeat=2), *values, strict=True):
                    writer.writerow((*prefix, a, b, *metrics))
        self._pair_blocks.clear()

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self._write_pairs()
        for name, data in self.documents.items():
            path = self.directory / f"{name}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(encode(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        for name, rows in self.rows.items():
            if name == "operators":
                path = self.directory / "operators.jsonl"
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(encode(row) + "\n" for row in rows), encoding="utf-8")
            else:
                path = self.directory / f"{name}.csv"
                tmp = path.with_suffix(".tmp")
                keys = dict.fromkeys(key for row in rows for key in row)
                with tmp.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(keys))
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({k: _cell(v) for k, v in row.items()})
            tmp.replace(path)
        for name, values in self.arrays.items():
            if values:
                path = self.directory / f"{name}.npz"
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez_compressed(stream, **values)
                tmp.replace(path)
