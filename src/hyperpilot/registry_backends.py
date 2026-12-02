"""Where the registry keeps champions, history and fitted pipelines.

The gate's decisions are only worth something if they outlive the process that
made them. On a laptop the filesystem does that perfectly well. On the free
hosting this app runs on it does not: the container's disk is wiped on every
restart, so a model somebody shipped on Monday is gone on Tuesday while the
dataset it was trained on is still sitting in MongoDB. That asymmetry is the
bug this module exists to fix.

So the registry's storage follows the experiment store. With a MongoDB URI
configured, champions and artifacts go there and survive a restart. Without
one, the filesystem backend is used and is perfectly durable, because a
machine that has no Mongo is a machine whose disk sticks around.

Nothing is migrated between the two. A deployment that gains a database keeps
its old on-disk registry exactly where it was and starts a fresh one in Mongo,
which is the honest behaviour: silently importing champions whose artifacts
were never verified against the new store would be worse than starting clean.
"""

from __future__ import annotations

import io
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib

CHAMPION_FILE = "champion.json"
HISTORY_FILE = "history.jsonl"


class RegistryBackend(ABC):
    """Storage for one registry. Keys are ``<dataset>__<model>``."""

    #: Shown in the UI so it is obvious whether a champion will survive a restart.
    name: str = "unknown"

    #: True when a champion written here outlives the process.
    durable: bool = True

    @abstractmethod
    def list_keys(self) -> list[str]: ...

    @abstractmethod
    def read_champion(self, key: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def write_champion(self, key: str, meta: dict[str, Any]) -> None: ...

    @abstractmethod
    def read_history(self, key: str) -> list[dict[str, Any]]: ...

    @abstractmethod
    def append_history(self, key: str, meta: dict[str, Any]) -> None: ...

    @abstractmethod
    def write_artifact(self, key: str, version: str, pipeline: Any) -> None: ...

    @abstractmethod
    def read_artifact(self, key: str, version: str) -> Any: ...

    @abstractmethod
    def has_artifact(self, key: str, version: str) -> bool: ...


class FileRegistryBackend(RegistryBackend):
    """One directory per key. The original layout, unchanged."""

    name = "filesystem"
    durable = True

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, key: str) -> Path:
        path = self.root / key
        (path / "versions").mkdir(parents=True, exist_ok=True)
        return path

    def list_keys(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def read_champion(self, key: str) -> dict[str, Any] | None:
        path = self._dir(key) / CHAMPION_FILE
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def write_champion(self, key: str, meta: dict[str, Any]) -> None:
        (self._dir(key) / CHAMPION_FILE).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    def read_history(self, key: str) -> list[dict[str, Any]]:
        path = self._dir(key) / HISTORY_FILE
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append_history(self, key: str, meta: dict[str, Any]) -> None:
        with (self._dir(key) / HISTORY_FILE).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, default=str) + "\n")

    def _artifact_path(self, key: str, version: str) -> Path:
        return self._dir(key) / "versions" / f"{version}.joblib"

    def write_artifact(self, key: str, version: str, pipeline: Any) -> None:
        joblib.dump(pipeline, self._artifact_path(key, version))

    def read_artifact(self, key: str, version: str) -> Any:
        path = self._artifact_path(key, version)
        if not path.exists():
            raise FileNotFoundError(f"no artifact for {key}/{version}")
        return joblib.load(path)

    def has_artifact(self, key: str, version: str) -> bool:
        return self._artifact_path(key, version).exists()


class MongoRegistryBackend(RegistryBackend):
    """Champions and fitted pipelines in MongoDB, so they survive a restart.

    Pipelines go to GridFS rather than inline: a random forest of 700 trees
    serialises well past the 16MB cap on a single document, and a registry
    that works until somebody picks a bigger model is not working.
    """

    name = "mongodb"
    durable = True

    CHAMPIONS = "registry_champions"
    HISTORY = "registry_history"
    BUCKET = "registry_artifacts"

    def __init__(self, database: Any) -> None:
        import gridfs

        self.db = database
        self.fs = gridfs.GridFSBucket(database, bucket_name=self.BUCKET)
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        from pymongo import ASCENDING

        self.db[self.CHAMPIONS].create_index([("key", ASCENDING)], unique=True)
        self.db[self.HISTORY].create_index([("key", ASCENDING), ("registered_at", ASCENDING)])

    @staticmethod
    def _filename(key: str, version: str) -> str:
        return f"{key}/{version}.joblib"

    def list_keys(self) -> list[str]:
        return sorted(self.db[self.CHAMPIONS].distinct("key"))

    def read_champion(self, key: str) -> dict[str, Any] | None:
        doc = self.db[self.CHAMPIONS].find_one({"key": key}, {"_id": False})
        return doc.get("meta") if doc else None

    def write_champion(self, key: str, meta: dict[str, Any]) -> None:
        self.db[self.CHAMPIONS].replace_one({"key": key}, {"key": key, "meta": meta}, upsert=True)

    def read_history(self, key: str) -> list[dict[str, Any]]:
        cursor = self.db[self.HISTORY].find({"key": key}, {"_id": False}).sort("_id", 1)
        return [doc["meta"] for doc in cursor if "meta" in doc]

    def append_history(self, key: str, meta: dict[str, Any]) -> None:
        self.db[self.HISTORY].insert_one({"key": key, "registered_at": meta.get("registered_at"), "meta": meta})

    def write_artifact(self, key: str, version: str, pipeline: Any) -> None:
        buffer = io.BytesIO()
        joblib.dump(pipeline, buffer)
        buffer.seek(0)
        self.fs.upload_from_stream(self._filename(key, version), buffer)

    def _find_artifact(self, key: str, version: str):
        name = self._filename(key, version)
        # Newest first: a re-upload of the same name should win.
        return self.fs.find({"filename": name}).sort("uploadDate", -1).limit(1)

    def read_artifact(self, key: str, version: str) -> Any:
        for grid_out in self._find_artifact(key, version):
            return joblib.load(io.BytesIO(grid_out.read()))
        raise FileNotFoundError(f"no artifact for {key}/{version}")

    def has_artifact(self, key: str, version: str) -> bool:
        return any(True for _ in self._find_artifact(key, version))


def build_backend(settings, root: str | Path | None = None) -> RegistryBackend:
    """Pick a backend: the caller's path wins, then Mongo, then the filesystem.

    An explicit ``root`` always means the filesystem. Tests and the CLI pass
    one to get an isolated registry, and quietly routing that to a shared
    database would be a nasty surprise.
    """
    if root is not None:
        return FileRegistryBackend(root)

    if getattr(settings, "use_mongo", False):
        try:
            from pymongo import MongoClient

            from .store.mongo import _tls_options

            # The same certifi bundle the experiment store uses. Without it a
            # python.org macOS build fails Atlas's certificate check, and the
            # registry would quietly sit on an ephemeral disk while the store
            # beside it connected perfectly well.
            client = MongoClient(
                settings.mongodb_uri,
                serverSelectionTimeoutMS=5000,
                appname="hyperpilot-registry",
                **_tls_options(settings.mongodb_uri),
            )
            return MongoRegistryBackend(client[settings.mongodb_db])
        except Exception:
            # Degrade, never crash. A registry on an ephemeral disk is worse
            # than one in Mongo, but it is far better than a page that will
            # not load at all.
            pass

    return FileRegistryBackend(settings.registry_dir)
