"""Face Set folders: names, manifest, copies and selection rules."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.helpers import face_sets
from app.helpers.face_sets import (
    BrokenFaceSet,
    FaceSetError,
    active_face_set,
    create_face_set,
    list_face_sets,
    read_face_set,
    update_face_set,
)


def make_photos(folder: Path, *names: str) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in names:
        path = folder / name
        path.write_bytes(f"pixels of {name}".encode())
        sources.append(str(path))
    return sources


@pytest.fixture
def store(tmp_path):
    return tmp_path / "store"


@pytest.fixture
def photos(tmp_path):
    return make_photos(tmp_path / "originals", "a.JPG", "b.png", "c.webp")


# -- Saving and reading --------------------------------------------------------
def test_round_trip_keeps_everything(store, photos):
    created, duplicates = create_face_set(
        store, "  My   set ", "Median", photos
    )
    assert duplicates == 0
    assert read_face_set(created.path) == created
    assert created.name == "My set"
    assert created.merge_method == "Median"
    assert created.files == ("photo_001.jpg", "photo_002.png", "photo_003.webp")
    for source, path in zip(photos, created.photo_paths):
        assert Path(path).read_bytes() == Path(source).read_bytes()


def test_manifest_is_portable_and_anonymous(store, photos, tmp_path):
    created, _ = create_face_set(store, "Portable", "Mean", photos)
    text = (created.path / face_sets.MANIFEST_NAME).read_text(encoding="utf-8")
    assert "originals" not in text and "a.JPG" not in text
    assert str(tmp_path) not in text and tmp_path.name not in text

    elsewhere = tmp_path / "other computer" / "renamed folder"
    shutil.copytree(created.path, elsewhere)
    shutil.rmtree(store)
    copied = read_face_set(elsewhere)
    assert copied.name == "Portable"
    assert all(Path(path).is_file() for path in copied.photo_paths)


def test_identical_photo_is_stored_once(store, photos, tmp_path):
    twin = tmp_path / "twin.jpg"
    shutil.copy(photos[0], twin)
    created, duplicates = create_face_set(
        store, "Twins", "Mean", [*photos, str(twin)]
    )
    assert duplicates == 1
    assert len(created.files) == 3


def test_failed_save_leaves_nothing(store, photos, tmp_path):
    with pytest.raises(FaceSetError, match="Photo not found"):
        create_face_set(
            store, "Broken", "Mean", [*photos, str(tmp_path / "gone.jpg")]
        )
    assert list(store.iterdir()) == []


@pytest.mark.parametrize(
    "arguments", [("x", "Average", 1), ("x", "Mean", 0), ("   ", "Mean", 1)]
)
def test_invalid_requests_are_refused(store, photos, arguments):
    name, method, count = arguments
    with pytest.raises(FaceSetError):
        create_face_set(store, name, method, photos[:count])


# -- Names ---------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, folder",
    [
        ('a/b\\c:d*e?"f<g>h|', "a_b_c_d_e__f_g_h_"),
        ("Zoé 日本語 😀", "Zoé 日本語 😀"),
        ("CON", "_CON"),
        ("nul.txt", "_nul.txt"),
        ("..", "face_set"),
        ("///", "face_set"),
        ("ends with dots...", "ends with dots"),
        ("x" * 100, "x" * face_sets.MAX_FOLDER_NAME_LENGTH),
    ],
)
def test_every_name_gives_a_valid_folder(store, photos, name, folder):
    created, _ = create_face_set(store, name, "Mean", photos[:1])
    assert created.path.name == folder
    assert created.path.parent == store
    assert read_face_set(created.path).name == name


def test_name_limits(store, photos):
    with pytest.raises(FaceSetError, match="too long"):
        create_face_set(store, "x" * 101, "Mean", photos)
    assert face_sets.clean_name("two\nlines\x00") == "two lines"


def test_duplicate_names_are_refused_whatever_the_case(store, photos):
    create_face_set(store, "Zoé", "Mean", photos)
    for name in ("Zoé", "ZOÉ", "Zoe\u0301"):
        with pytest.raises(FaceSetError, match="already exists"):
            create_face_set(store, name, "Mean", photos)


def test_different_names_with_the_same_folder_name(store, photos):
    first, _ = create_face_set(store, "a/b", "Mean", photos)
    second, _ = create_face_set(store, "a:b", "Mean", photos)
    assert first.path.name == "a_b"
    assert second.path.name == "a_b (2)"
    assert [entry.name for entry in list_face_sets(store)] == ["a/b", "a:b"]


# -- Damaged folders -----------------------------------------------------------
def edit_manifest(folder: Path, **changes) -> None:
    path = folder / face_sets.MANIFEST_NAME
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"format_version": 99}, "newer version"),
        ({"format_version": "1"}, "format version"),
        ({"merge_method": "Max"}, "merge method"),
        ({"photos": []}, "no photo"),
        ({"photos": "photo_001.jpg"}, "no photo"),
        ({"photos": ["../secret.jpg"]}, "Invalid photo"),
        ({"photos": ["C:\\secret.jpg"]}, "Invalid photo"),
        ({"photos": ["script.py"]}, "Invalid photo"),
        ({"photos": [None]}, "Invalid photo"),
    ],
)
def test_damaged_manifest_gives_a_clear_message(store, photos, changes, message):
    created, _ = create_face_set(store, "Damaged", "Mean", photos)
    edit_manifest(created.path, **changes)
    with pytest.raises(FaceSetError, match=message):
        read_face_set(created.path)


def test_list_shows_damaged_sets_and_ignores_other_folders(store, photos):
    good, _ = create_face_set(store, "Good", "Mean", photos)
    bad, _ = create_face_set(store, "Bad", "Mean", photos)
    (bad.path / face_sets.MANIFEST_NAME).write_text("{ not json", encoding="utf-8")
    (store / "holiday photos").mkdir()
    (store / ".faceset-unfinished").mkdir()
    entries = list_face_sets(store)
    assert [type(entry) for entry in entries] == [BrokenFaceSet, face_sets.FaceSet]
    assert "cannot be read" in entries[0].error
    assert entries[1] == good
    assert list_face_sets(store / "does not exist") == []


def test_sets_saved_with_a_main_photo_are_still_read(store, photos):
    created, _ = create_face_set(store, "Old", "Mean", photos)
    edit_manifest(created.path, main_photo="photo_002.png")
    assert read_face_set(created.path) == created
    assert Path(created.cover_path).name == "photo_001.jpg"


def test_missing_photos_are_reported(store, photos):
    created, _ = create_face_set(store, "Missing", "Mean", photos)
    (created.path / "photo_002.png").unlink()
    assert face_sets.missing_photos(read_face_set(created.path)) == ["photo_002.png"]


# -- Editing -------------------------------------------------------------------
def test_edit_keeps_the_folder_and_returns_removed_files(store, photos, tmp_path):
    created, _ = create_face_set(store, "Before", "Mean", photos)
    extra = make_photos(tmp_path / "more", "d.jpg")
    updated, removed, duplicates = update_face_set(
        created,
        name="After",
        merge_method="Median",
        files=["photo_003.webp", "photo_001.jpg"],
        added=[*extra, photos[0]],
    )
    assert read_face_set(created.path) == updated
    assert updated.path == created.path
    assert updated.files == ("photo_003.webp", "photo_001.jpg", "photo_004.jpg")
    assert (updated.name, updated.merge_method) == ("After", "Median")
    assert duplicates == 1
    # Deleting is the caller's decision
    assert removed == [created.path / "photo_002.png"]
    assert removed[0].is_file()


def test_failed_edit_changes_nothing(store, photos, tmp_path):
    created, _ = create_face_set(store, "Stable", "Mean", photos)
    before = sorted(path.name for path in created.path.iterdir())
    extra = make_photos(tmp_path / "more", "d.jpg")
    with pytest.raises(FaceSetError):
        update_face_set(
            created,
            name="Stable",
            merge_method="Mean",
            files=created.files,
            added=[*extra, str(tmp_path / "gone.jpg")],
        )
    assert read_face_set(created.path) == created
    assert sorted(path.name for path in created.path.iterdir()) == before


def test_edit_refuses_an_empty_set_and_a_used_name(store, photos):
    created, _ = create_face_set(store, "One", "Mean", photos)
    create_face_set(store, "Two", "Mean", photos)
    with pytest.raises(FaceSetError, match="at least one"):
        update_face_set(created, name="One", merge_method="Mean", files=[])
    with pytest.raises(FaceSetError, match="already exists"):
        update_face_set(created, name="two", merge_method="Mean", files=created.files)
    renamed, _, _ = update_face_set(
        created, name="ONE", merge_method="Mean", files=created.files
    )
    assert renamed.name == "ONE"


# -- Which set does a target face use? -----------------------------------------
def make_window(*sets) -> SimpleNamespace:
    faces = {}
    for face_set in sets:
        for path in face_set.photo_paths:
            faces[f"{face_set.name}-{Path(path).stem[-1]}"] = SimpleNamespace(
                media_path=path
            )
    faces["single"] = SimpleNamespace(media_path="elsewhere/photo_001.jpg")
    return SimpleNamespace(
        input_faces=faces,
        loaded_face_sets={face_sets.path_key(s.path): s for s in sets},
    )


def make_target(*face_ids, embeddings=()):
    return SimpleNamespace(
        assigned_input_faces=dict.fromkeys(face_ids, {}),
        assigned_merged_embeddings=dict.fromkeys(embeddings, {}),
    )


def test_set_is_active_only_for_exactly_its_photos(store, photos):
    a, _ = create_face_set(store, "A", "Median", photos)
    b, _ = create_face_set(store, "B", "Mean", photos)
    window = make_window(a, b)
    assert active_face_set(window, make_target("A-1", "A-2", "A-3")) == a
    assert active_face_set(window, make_target("A-3", "A-1", "A-2")) == a
    assert active_face_set(window, make_target("B-1", "B-2", "B-3")) == b
    for ids in (
        ("A-1", "A-2"),
        ("A-1", "A-2", "A-3", "single"),
        ("A-1", "A-2", "A-3", "B-1"),
        ("single",),
        ("unknown",),
        (),
    ):
        assert active_face_set(window, make_target(*ids)) is None
    mixed = make_target("A-1", "A-2", "A-3", embeddings=["e"])
    assert active_face_set(window, mixed) is None
    window.loaded_face_sets = {}
    assert active_face_set(window, make_target("A-1", "A-2", "A-3")) is None


def test_set_stays_active_without_a_photo_that_is_not_loaded(store, photos):
    a, _ = create_face_set(store, "A", "Median", photos)
    window = make_window(a)
    del window.input_faces["A-2"]
    assert active_face_set(window, make_target("A-1", "A-3")) == a


def test_loaded_sets_survive_json_and_ignore_bad_entries(store, photos, capsys):
    a, _ = create_face_set(store, "A", "Median", photos)
    b, _ = create_face_set(store, "B", "Mean", photos)
    window = make_window(a)
    window.loaded_face_sets[face_sets.path_key(b.path)] = b  # No photo loaded
    saved = json.loads(json.dumps(face_sets.serialize_loaded(window)))
    assert [entry["name"] for entry in saved] == ["A"]
    restored = face_sets.deserialize_loaded([*saved, {"path": "x"}, None, 3])
    assert list(restored) == [face_sets.path_key(a.path)]
    window.loaded_face_sets = restored
    target = make_target("A-1", "A-2", "A-3")
    active = active_face_set(window, target)
    assert active is not None
    assert active == a
    assert "Ignoring an invalid saved Face Set" in capsys.readouterr().out
    assert face_sets.deserialize_loaded(None) == {}


def test_added_photo_never_overwrites_a_stored_one(store, photos, tmp_path):
    face_set, _ = create_face_set(store, "Set", "Mean", photos[:1])
    extra = make_photos(tmp_path / "more", "d.jpg")
    stored = face_set.path / face_set.files[0]
    capitals = face_set.path / stored.name.upper()  # As renamed by another program
    stored.rename(capitals)
    edit_manifest(face_set.path, photos=[capitals.name])
    face_set = read_face_set(face_set.path)
    content = capitals.read_bytes()

    updated, removed, _ = update_face_set(
        face_set, name="Set", merge_method="Mean", files=face_set.files, added=extra
    )
    assert capitals.read_bytes() == content and removed == []
    assert updated.files == ("PHOTO_001.JPG", "photo_002.jpg")
    assert not face_sets.missing_photos(updated)


def test_copy_skips_a_name_already_taken(photos, tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    taken = folder / "photo_002.png"
    taken.write_bytes(b"other")
    created: list[Path] = []
    names, _ = face_sets._copy_photos(folder, photos, created=created)
    assert names == ["photo_001.jpg", "photo_003.png", "photo_004.webp"]
    assert taken.read_bytes() == b"other" and taken not in created


def test_same_photo_selected_twice_is_not_the_set(store, photos):
    face_set, _ = create_face_set(store, "Set", "Mean", photos)
    window = make_window(face_set)
    ids = ["Set-1", "Set-2", "Set-3"]
    assert active_face_set(window, make_target(*ids)) == face_set
    window.input_faces["copy"] = window.input_faces[ids[0]]
    assert active_face_set(window, make_target(*ids, "copy")) is None


@pytest.mark.parametrize(
    "changes",
    [{"photos": "abc"}, {"photos": None}, {"path": ""}, {"path": 3}, {"path": None}],
)
def test_saved_set_with_wrong_types_is_ignored(changes, capsys):
    entry = {"path": "sets/a", "name": "A", "merge_method": "Mean", "photos": ["a.png"]}
    assert len(face_sets.deserialize_loaded([entry])) == 1
    assert face_sets.deserialize_loaded([{**entry, **changes}]) == {}
    assert "[WARN]" in capsys.readouterr().out
