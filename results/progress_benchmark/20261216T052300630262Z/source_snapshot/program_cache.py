
import contextlib
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time

VERSION = 2
MAX_BYTES = 1_000_000

def canonical(value):
    def check(item, depth=0):
        if depth > 40:
            raise ValueError("JSON nesting limit")
        if type(item) in (str, int, bool, type(None)):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                check(child, depth + 1)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child, depth + 1)
            return
        raise ValueError(f"Unsupported input/output type: {type(item).__name__}")
    check(value)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    if len(encoded.encode()) > MAX_BYTES:
        raise ValueError("JSON size limit")
    return encoded


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def schema(value):
    if type(value) is dict:
        return {"dict": {key: schema(item) for key, item in sorted(value.items())}}
    if type(value) is list:
        variants = {canonical(schema(item)) for item in value}
        return {"list": [json.loads(item) for item in sorted(variants)]}
    return type(value).__name__


def input_guard(arguments, static_paths=()):
    canonical(arguments)
    fixed = {}
    for path in static_paths:
        current = arguments
        for part in path:
            current = current[part]
        fixed[canonical(list(path))] = digest(current)
    return {"schema": schema(arguments), "static": fixed}


def guard_key(guard):
    def coarse(value, record=False):
        if type(value) is dict and record:
            return {"dict": True}
        if type(value) is dict and "list" in value:
            return {"list": sorted({canonical(coarse(item, True)) for item in value["list"]})}
        if type(value) is dict and "dict" in value:
            return {"dict": {key: coarse(item) for key, item in value["dict"].items()}}
        return value
    return {"schema": coarse(guard["schema"]), "static": guard["static"]}


def guards_compatible(cached, current, *, allow_extra_fields=False):
    def compatible(left, right, record=False):
        if type(left) is dict and type(right) is dict and "list" in left and "list" in right:
            if not right["list"]:
                return True
            if not left["list"]:
                return False
            if left == right:
                return True
            return (allow_extra_fields and all(any(compatible(a, b, True) for b in right["list"])
                                               for a in left["list"]) and
                    all(any(compatible(a, b, True) for a in left["list"])
                        for b in right["list"]))
        if type(left) is dict and type(right) is dict and "dict" in left and "dict" in right:
            left_keys, right_keys = left["dict"].keys(), right["dict"].keys()
            if left_keys != right_keys and (not record or not allow_extra_fields or not left_keys <= right_keys):
                return False
            return all(compatible(left["dict"][key], right["dict"][key]) for key in left_keys)
        return left == right
    return cached.get("static") == current.get("static") and compatible(cached.get("schema"), current.get("schema"))


class ProgramCache:
    
    def __init__(self, path, *, max_entries=128, ttl_seconds=86400):
        if max_entries < 1 or ttl_seconds <= 0:
            raise ValueError("Cache capacity and TTL must be positive")
        self.path = Path(path)
        self.max_entries, self.ttl_seconds = max_entries, ttl_seconds
        self.closed = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS programs (key TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL, created REAL NOT NULL, accessed REAL NOT NULL)")

    @contextlib.contextmanager
    def _connect(self):
        if self.closed:
            raise RuntimeError("Cache is closed")
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:  
                yield db
        finally:
            db.close()

    def get(self, key, *, evict=True):
        now = time.time()
        with self._connect() as db:
            row = db.execute("SELECT payload,checksum,created FROM programs WHERE key=?", (key,)).fetchone()
            if row is None:
                return None
            raw, checksum, created = row
            try:
                entry = json.loads(raw)
                valid = (now - created < self.ttl_seconds and created <= now
                         and hashlib.sha256(raw.encode()).hexdigest() == checksum
                         and entry["version"] == VERSION and type(entry["cells"]) is list
                         and entry["cells"] and all(type(cell) is str for cell in entry["cells"]))
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                if evict:
                    db.execute("DELETE FROM programs WHERE key=?", (key,))
                return None
            db.execute("UPDATE programs SET accessed=? WHERE key=?", (now, key))
            return entry

    def keys_with_prefix(self, prefix):
        with self._connect() as db:
            rows = db.execute("SELECT key FROM programs WHERE key LIKE ? ORDER BY accessed DESC", (prefix + ":%",)).fetchall()
        return [row[0] for row in rows]

    def put(self, key, *, cells, guard, admission):
        raw = canonical({"version": VERSION, "cells": cells, "guard": guard, "admission": admission})
        now = time.time()
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO programs VALUES(?,?,?,?,?)",
                       (key, raw, hashlib.sha256(raw.encode()).hexdigest(), now, now))
            db.execute("DELETE FROM programs WHERE key IN (SELECT key FROM programs ORDER BY accessed DESC, key LIMIT -1 OFFSET ?)", (self.max_entries,))

    def delete(self, key):
        with self._connect() as db:
            db.execute("DELETE FROM programs WHERE key=?", (key,))

    def close(self):
        self.closed = True
