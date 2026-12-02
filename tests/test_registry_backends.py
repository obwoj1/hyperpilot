"""The registry's storage backend.

These run offline, so the MongoDB backend is exercised through a small fake
that stands in for the pieces of pymongo and GridFS it touches. That is
enough to pin the contract: what the registry asks of a backend, and that
both backends answer it the same way. The real cluster is checked by hand.
"""

from __future__ import annotations

import io

import joblib
import pytest

from hyperpilot.registry import Registry
from hyperpilot.registry_backends import (
    FileRegistryBackend,
    MongoRegistryBackend,
    RegistryBackend,
    build_backend,
)


class FakeCollection:
    def __init__(self):
        self.docs: list[dict] = []

    def create_index(self, *a, **k):
        return None

    def find_one(self, query, projection=None):
        return next((d for d in self.docs if all(d.get(k) == v for k, v in query.items())), None)

    def find(self, query, projection=None):
        return _Cursor([d for d in self.docs if all(d.get(k) == v for k, v in query.items())])

    def replace_one(self, query, doc, upsert=False):
        self.docs = [d for d in self.docs if not all(d.get(k) == v for k, v in query.items())]
        self.docs.append(doc)

    def insert_one(self, doc):
        self.docs.append(doc)

    def distinct(self, field):
        return sorted({d[field] for d in self.docs if field in d})


class _Cursor(list):
    def sort(self, *a, **k):
        return self

    def limit(self, n):
        return _Cursor(self[:n])


class FakeBucket:
    def __init__(self):
        self.files: dict[str, bytes] = {}

    def upload_from_stream(self, filename, stream):
        self.files[filename] = stream.read()

    def find(self, query):
        name = query.get("filename")
        hits = [_GridOut(self.files[name])] if name in self.files else []
        return _Cursor(hits)


class _GridOut:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeDB(dict):
    def __missing__(self, key):
        self[key] = FakeCollection()
        return self[key]


@pytest.fixture
def mongo_backend(monkeypatch):
    backend = MongoRegistryBackend.__new__(MongoRegistryBackend)
    backend.db = FakeDB()
    backend.fs = FakeBucket()
    return backend


@pytest.fixture
def file_backend(tmp_path):
    return FileRegistryBackend(tmp_path / "reg")


@pytest.fixture(params=["file", "mongo"])
def backend(request, file_backend, mongo_backend):
    return file_backend if request.param == "file" else mongo_backend


class Dummy:
    """Something joblib can round-trip, standing in for a pipeline."""

    def __init__(self, tag):
        self.tag = tag

    def __eq__(self, other):
        return isinstance(other, Dummy) and other.tag == self.tag


# -- the contract both backends must satisfy --------------------------------


def test_an_artifact_round_trips(backend: RegistryBackend):
    backend.write_artifact("ds__model", "v1", Dummy("hello"))

    assert backend.read_artifact("ds__model", "v1") == Dummy("hello")


def test_a_missing_artifact_raises(backend: RegistryBackend):
    with pytest.raises(FileNotFoundError, match="no artifact"):
        backend.read_artifact("ds__model", "nope")


def test_has_artifact_answers_both_ways(backend: RegistryBackend):
    backend.write_artifact("ds__model", "v1", Dummy("x"))

    assert backend.has_artifact("ds__model", "v1")
    assert not backend.has_artifact("ds__model", "v2")
    assert not backend.has_artifact("other__model", "v1")


def test_a_champion_round_trips(backend: RegistryBackend):
    assert backend.read_champion("ds__model") is None

    backend.write_champion("ds__model", {"version": "v1"})

    assert backend.read_champion("ds__model") == {"version": "v1"}


def test_writing_a_champion_replaces_the_previous_one(backend: RegistryBackend):
    backend.write_champion("ds__model", {"version": "v1"})
    backend.write_champion("ds__model", {"version": "v2"})

    assert backend.read_champion("ds__model") == {"version": "v2"}


def test_history_appends_in_order(backend: RegistryBackend):
    backend.append_history("ds__model", {"version": "v1", "registered_at": "a"})
    backend.append_history("ds__model", {"version": "v2", "registered_at": "b"})

    assert [h["version"] for h in backend.read_history("ds__model")] == ["v1", "v2"]


def test_history_is_per_key(backend: RegistryBackend):
    backend.append_history("a__m", {"version": "v1"})
    backend.append_history("b__m", {"version": "v9"})

    assert [h["version"] for h in backend.read_history("a__m")] == ["v1"]
    assert backend.read_history("c__m") == []


def test_keys_lists_what_has_a_champion(mongo_backend):
    mongo_backend.write_champion("b__m", {"version": "v1"})
    mongo_backend.write_champion("a__m", {"version": "v1"})

    assert mongo_backend.list_keys() == ["a__m", "b__m"]


# -- choosing a backend -----------------------------------------------------


class Settings:
    def __init__(self, *, use_mongo=False, registry_dir="/tmp/hyperpilot-x"):
        self.use_mongo = use_mongo
        self.registry_dir = registry_dir
        self.mongodb_uri = "mongodb://example"
        self.mongodb_db = "hyperpilot"


def test_an_explicit_root_always_means_the_filesystem(tmp_path):
    """Tests and the CLI pass a path to get isolation; honour it."""
    chosen = build_backend(Settings(use_mongo=True), tmp_path / "mine")

    assert isinstance(chosen, FileRegistryBackend)
    assert chosen.root == tmp_path / "mine"


def test_without_mongo_it_falls_to_the_filesystem(tmp_path):
    chosen = build_backend(Settings(registry_dir=str(tmp_path / "r")))

    assert isinstance(chosen, FileRegistryBackend)


def test_atlas_gets_the_same_ca_bundle_as_the_experiment_store(tmp_path, monkeypatch):
    """The failure this prevents is silent, which is why it is pinned.

    Without certifi, a python.org macOS build fails Atlas's certificate check
    and ``build_backend`` falls back to the filesystem. The app then shows a
    MongoDB experiment store beside a registry quietly sitting on a disk that
    will be wiped, and nothing anywhere says so.
    """
    captured = {}

    class FakeClient(dict):
        def __init__(self, uri, **kwargs):
            captured["uri"] = uri
            captured["kwargs"] = kwargs

        def __getitem__(self, name):
            return FakeDB()

    monkeypatch.setattr("pymongo.MongoClient", FakeClient)
    monkeypatch.setattr("gridfs.GridFSBucket", lambda *a, **k: FakeBucket())
    monkeypatch.setattr(MongoRegistryBackend, "_ensure_indexes", lambda self: None)

    settings = Settings(use_mongo=True, registry_dir=str(tmp_path / "r"))
    settings.mongodb_uri = "mongodb+srv://user:pw@cluster.example.net/"
    chosen = build_backend(settings)

    assert isinstance(chosen, MongoRegistryBackend), "should have reached Mongo, not fallen back"
    assert "tlsCAFile" in captured["kwargs"], "Atlas needs the certifi bundle"


def test_an_unreachable_cluster_degrades_instead_of_crashing(tmp_path, monkeypatch):
    """Degrade, never crash: a dead cluster must not take the page down."""

    def explode(*a, **k):
        raise RuntimeError("no route to host")

    monkeypatch.setattr("pymongo.MongoClient", explode)
    chosen = build_backend(Settings(use_mongo=True, registry_dir=str(tmp_path / "r")))

    assert isinstance(chosen, FileRegistryBackend)


# -- the registry on top of a backend ---------------------------------------


def test_the_registry_uses_whatever_backend_it_is_given(mongo_backend, dataset):
    """Nothing in the gate should care where the bytes land."""
    registry = Registry(backend=mongo_backend)

    first = registry.submit(dataset=dataset, model="hist_gradient_boosting", params={"max_iter": 100})
    assert first.promoted
    assert registry.keys() == [f"{dataset.name}__hist_gradient_boosting"]

    loaded = registry.load_pipeline(f"{dataset.name}__hist_gradient_boosting")
    assert loaded is not None


def test_two_submissions_in_one_second_do_not_collide(mongo_backend, dataset):
    """The version suffix guard has to work through the backend too."""
    registry = Registry(backend=mongo_backend)
    key = f"{dataset.name}__hist_gradient_boosting"

    registry.submit(dataset=dataset, model="hist_gradient_boosting", params={"max_iter": 100})
    registry.submit(dataset=dataset, model="hist_gradient_boosting", params={"max_iter": 120})

    versions = [h["version"] for h in registry.history(key)]
    assert len(versions) == len(set(versions)), "a second submission overwrote the first"


def test_root_is_none_when_the_registry_is_not_on_disk(mongo_backend):
    assert Registry(backend=mongo_backend).root is None


def test_joblib_is_what_crosses_the_wire(mongo_backend):
    """The bytes in the bucket must be a real joblib payload, not a repr."""
    mongo_backend.write_artifact("ds__m", "v1", Dummy("payload"))

    raw = mongo_backend.fs.files["ds__m/v1.joblib"]

    assert joblib.load(io.BytesIO(raw)) == Dummy("payload")
