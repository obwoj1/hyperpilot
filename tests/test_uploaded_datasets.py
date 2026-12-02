"""Uploaded tables persisted in the store.

The property that matters here is not that an upload can be saved. It is that
it can be rebuilt into the *identical* three-way split later. The promotion
gate's only promise is that a challenger beat the champion on rows neither was
chosen with; for an upload, that promise is only true if the split survives
the browser session that produced it.
"""

from __future__ import annotations

import pytest

from hyperpilot.data import (
    UPLOAD_PREFIX,
    dataset_choices,
    is_upload,
    load_dataset,
    load_upload,
    sample_frame,
    save_upload,
    upload_id,
    uploaded_choices,
)
from hyperpilot.store.base import MAX_STORED_CSV_BYTES
from hyperpilot.store.local import LocalStore


@pytest.fixture
def csv_text():
    return sample_frame(200, seed=472).to_csv(index=False)


@pytest.fixture
def saved(store, csv_text):
    dataset_id = save_upload(
        csv_text,
        target="churned",
        positive_label="yes",
        source_name="customers.csv",
        store=store,
    )
    return dataset_id, store


def test_an_upload_round_trips_through_the_store(saved):
    dataset_id, store = saved
    dataset = load_upload(dataset_id, store=store)

    assert dataset.name == dataset_id
    assert len(dataset.X_train) and len(dataset.X_val) and len(dataset.X_test)


def test_the_split_is_identical_on_every_reload(saved):
    """The whole point. A gate cannot be honest against a moving split."""
    dataset_id, store = saved

    first = load_upload(dataset_id, store=store)
    second = load_upload(dataset_id, store=store)

    assert first.X_test.equals(second.X_test)
    assert (first.y_test == second.y_test).all()
    assert first.X_val.equals(second.X_val)


def test_load_dataset_resolves_an_upload_id(saved, monkeypatch):
    """Everything downstream calls load_dataset; uploads must go through it."""
    dataset_id, store = saved
    monkeypatch.setattr("hyperpilot.store.get_store", lambda *a, **k: store)

    dataset = load_dataset(dataset_id)

    assert dataset.name == dataset_id


def test_the_same_file_and_question_reuse_one_id(store, csv_text):
    """Re-uploading must not pile up duplicates of the same table."""
    first = save_upload(csv_text, target="churned", positive_label="yes", source_name="c.csv", store=store)
    second = save_upload(csv_text, target="churned", positive_label="yes", source_name="c.csv", store=store)

    assert first == second
    assert len(store.list_datasets()) == 1


def test_a_different_question_on_the_same_file_is_a_different_dataset(csv_text):
    """Predicting churn and predicting contract type are not the same study."""
    as_churn = upload_id(csv_text, target="churned", positive_label="yes", source_name="c.csv")
    as_contract = upload_id(csv_text, target="contract", positive_label="one-year", source_name="c.csv")

    assert as_churn != as_contract


def test_the_id_is_safe_to_use_as_a_registry_key(csv_text):
    """The id becomes part of a directory name, so no separators in it."""
    dataset_id = upload_id(csv_text, target="churned", positive_label="yes", source_name="../../etc/passwd.csv")

    assert is_upload(dataset_id)
    assert dataset_id.startswith(UPLOAD_PREFIX)
    assert "/" not in dataset_id
    assert "\\" not in dataset_id
    assert ":" not in dataset_id
    assert ".." not in dataset_id


def test_an_oversized_table_is_refused_rather_than_stored(store):
    """The experiment store is not file hosting."""
    huge = "a,b\n" + ("1,yes\n" * 10) + "x" * (MAX_STORED_CSV_BYTES + 1)

    with pytest.raises(ValueError, match="store keeps at most"):
        save_upload(huge, target="b", positive_label="yes", source_name="big.csv", store=store)

    assert store.list_datasets() == []


def test_listing_uploads_leaves_the_csv_behind(saved):
    """A dropdown must not drag megabytes of table text with it."""
    _, store = saved

    listed = store.list_datasets()

    assert listed and "csv" not in listed[0]
    assert listed[0]["rows"] == 200


def test_a_missing_upload_raises_rather_than_inventing_data(store):
    with pytest.raises(KeyError, match="no uploaded dataset"):
        load_upload("upload-nothing-deadbeef", store=store)


def test_catalogue_choices_exclude_uploads_by_default(saved):
    """Published results come from the catalogue; keep it unpolluted."""
    _, store = saved

    assert all(not is_upload(key) for key, _ in dataset_choices())
    assert any(is_upload(key) for key, _ in dataset_choices(include_uploads=True, store=store))


def test_a_broken_store_does_not_take_the_dropdown_down(monkeypatch):
    """Degrade, never crash: a sick store must not blank the page."""

    class Broken(LocalStore):
        def list_datasets(self, *, limit: int = 50):
            raise RuntimeError("cluster unreachable")

    assert uploaded_choices(store=Broken("/tmp/hyperpilot-test-broken")) == []


def test_an_upload_goes_all_the_way_through_the_gate(tmp_path, store, csv_text):
    """The feature, end to end: upload, tune, ship, then be challenged.

    Before uploads were persisted this was impossible. A model tuned on your
    own table had nowhere to go, because the registry could not re-create the
    rows it would have to judge the next candidate on.
    """
    from hyperpilot.optimize import run_study
    from hyperpilot.registry import Registry

    dataset_id = save_upload(csv_text, target="churned", positive_label="yes", source_name="customers.csv", store=store)
    result = run_study(
        dataset=dataset_id,
        model="hist_gradient_boosting",
        strategy="random",
        n_trials=3,
        seed=472,
        store=store,
    )
    assert result.dataset == dataset_id

    registry = Registry(tmp_path / "reg")
    first = registry.submit(
        dataset=dataset_id,
        model="hist_gradient_boosting",
        params=result.best_params,
        study_id=result.study_id,
        store=store,
    )
    assert first.promoted

    # A deliberately crippled challenger: the gate has to be able to judge it,
    # which it can only do by rebuilding the upload's validation split.
    crippled = {**result.best_params, "max_iter": 100, "learning_rate": 0.5}
    second = registry.submit(dataset=dataset_id, model="hist_gradient_boosting", params=crippled, store=store)
    assert second.action in {"promoted", "rejected"}
    assert second.champion_score is not None, "the gate had no champion to compare against"
    assert registry.keys() == [f"{dataset_id}__hist_gradient_boosting"]


def test_a_run_reads_its_dataset_from_the_store_it_writes_to(tmp_path, csv_text):
    """A study told to use one store must not resolve data from another."""
    from hyperpilot.optimize import run_study

    theirs = LocalStore(tmp_path / "theirs")
    dataset_id = save_upload(csv_text, target="churned", positive_label="yes", source_name="c.csv", store=theirs)

    # The ambient store knows nothing about this upload.
    with pytest.raises(KeyError, match="no uploaded dataset"):
        run_study(dataset=dataset_id, n_trials=2, store=LocalStore(tmp_path / "empty"))

    result = run_study(dataset=dataset_id, n_trials=2, store=theirs)
    assert result.dataset == dataset_id


def _save(store, n: int, name: str) -> str:
    """One distinct upload, sized so each gets its own id."""
    return save_upload(
        sample_frame(100 + n, seed=472).to_csv(index=False),
        target="churned",
        positive_label="yes",
        source_name=name,
        store=store,
    )


def test_the_store_keeps_only_the_newest_uploads(store, monkeypatch):
    """Anyone can upload to a public app; the store must not grow forever."""
    monkeypatch.setattr("hyperpilot.store.base.MAX_STORED_UPLOADS", 3)

    ids = [_save(store, n, f"t{n}.csv") for n in range(6)]

    kept = {r["dataset_id"] for r in store.list_datasets()}
    assert len(kept) <= 3
    assert ids[-1] in kept, "the upload that just arrived must survive"
    assert ids[0] not in kept, "the oldest should have been evicted"


def test_eviction_never_strands_a_champion(tmp_path, store, monkeypatch):
    """Deleting the table under a champion leaves a model nobody can judge."""
    from hyperpilot.registry import Registry

    monkeypatch.setattr("hyperpilot.store.base.MAX_STORED_UPLOADS", 2)
    registry = Registry(tmp_path / "reg")

    oldest = _save(store, 0, "precious.csv")
    registry.submit(
        dataset=oldest,
        model="hist_gradient_boosting",
        params={"max_iter": 100},
        store=store,
    )
    monkeypatch.setattr("hyperpilot.data._champion_dataset_ids", lambda: {oldest})

    for n in range(1, 5):
        _save(store, n, f"t{n}.csv")

    kept = {r["dataset_id"] for r in store.list_datasets()}
    assert oldest in kept, "a dataset with a champion must not be evicted"


def test_champion_lookup_really_finds_a_shipped_upload(tmp_path, store, monkeypatch):
    """The protection above is only worth anything if this finds them."""
    from hyperpilot import data as data_module
    from hyperpilot.registry import Registry

    registry = Registry(tmp_path / "reg")
    dataset_id = _save(store, 0, "shipped.csv")
    registry.submit(dataset=dataset_id, model="hist_gradient_boosting", params={"max_iter": 100}, store=store)

    monkeypatch.setattr("hyperpilot.registry.Registry", lambda *a, **k: registry)
    assert dataset_id in data_module._champion_dataset_ids()


def test_an_unreadable_registry_does_not_block_eviction(monkeypatch):
    """The cap is the point; failing to read champions must not stop it."""
    from hyperpilot import data as data_module

    def explode(*a, **k):
        raise RuntimeError("registry directory is gone")

    monkeypatch.setattr("hyperpilot.registry.Registry", explode)
    assert data_module._champion_dataset_ids() == set()


def test_deleting_an_absent_dataset_is_not_an_error(store):
    assert store.delete_dataset("upload-nothing-deadbeef") is False


def test_uploads_carry_a_readable_label(saved):
    dataset_id, store = saved

    label = dict(uploaded_choices(store=store))[dataset_id]

    assert "customers.csv" in label
    assert "200" in label
