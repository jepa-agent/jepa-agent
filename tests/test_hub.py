"""jepa_agent.hub: Hub references, checksums, exported models, and the CLI over a fake Hub."""

import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from jepa_agent import hub
from jepa_agent.hub import (
    CARD,
    CHECKSUMS,
    CONFIG_FILE,
    FETCH_RECORD,
    WEIGHTS_FILE,
    HubRef,
    dataset_provenance,
    pin_data_path,
    resolve_data_path,
    resolve_hub_file,
    verify_checksums,
    write_checksums,
)

# -- references and local passthrough ----------------------------------------------


def test_hub_ref_parses_org_name_and_optional_revision():
    assert HubRef.parse("hf://org/name") == HubRef("org/name", None)
    assert HubRef.parse("hf://org/name@v1") == HubRef("org/name", "v1")
    assert str(HubRef("org/name", "v1")) == "hf://org/name@v1"
    for bad in ("hf://name", "hf:///name", "hf://org/", "hf://@org/name", "org/name"):
        with pytest.raises(ValueError):
            HubRef.parse(bad)


def test_hub_ref_parses_a_folder_inside_the_repo():
    assert HubRef.parse("hf://org/bench/umaze") == HubRef("org/bench", None, "umaze")
    assert HubRef.parse("hf://org/bench@v1/umaze/") == HubRef("org/bench", "v1", "umaze")
    assert HubRef.parse("hf://org/bench@v1/a/b") == HubRef("org/bench", "v1", "a/b")
    assert str(HubRef("org/bench", "v1", "umaze")) == "hf://org/bench@v1/umaze"
    assert str(HubRef("org/bench", None, "umaze")) == "hf://org/bench/umaze"
    for bad in (
        "hf://org/bench/",
        "hf://org/bench/.",
        "hf://org/bench/../x",
        "hf://org/bench/a@v1",
    ):
        with pytest.raises(ValueError, match="folder"):
            HubRef.parse(bad)


@pytest.mark.parametrize("revision", ["feature/x", "refs/pr/1", "release/candidate/one"])
def test_hub_paths_reject_ambiguous_revisions_before_download(revision):
    path = f"hf://org/bench@{revision}"
    with pytest.raises(ValueError, match="revision with a slash"):
        HubRef.parse(path)
    with pytest.raises(ValueError, match="revision with a slash"):
        hub.split_model_path(path)
    with pytest.raises(ValueError, match="revision with a slash"):
        resolve_hub_file(f"{path}/tasks.npz")


def test_a_named_revision_without_a_folder_still_works():
    assert HubRef.parse("hf://org/bench@feature") == HubRef("org/bench", "feature")


def test_subpaths_round_trip_with_commit_pins_and_version_tags():
    for revision in ("46af7f6", "a" * 40, "v1.2.3"):
        path = f"hf://org/name@{revision}/umaze/sg/ja-v0"
        assert str(HubRef.parse(path)) == path


def test_hub_ref_rejects_an_empty_or_trailing_slash_revision():
    for bad in ("hf://org/name@", "hf://org/name@v1/"):
        with pytest.raises(ValueError, match="revision"):
            HubRef.parse(bad)


def test_local_paths_pass_through_untouched(tmp_path):
    assert resolve_data_path(tmp_path / "pusht") == tmp_path / "pusht"
    assert resolve_data_path("data/pusht") == Path("data/pusht")
    assert resolve_data_path("hf:/not/a/hub/path") == Path("hf:/not/a/hub/path")


def test_hub_path_resolves_through_snapshot_download(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(repo_id, *, repo_type, revision):
        calls.append((repo_id, repo_type, revision))
        return str(tmp_path / "snap")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert resolve_data_path("hf://org/coll@v2") == tmp_path / "snap"
    assert calls == [("org/coll", "dataset", "v2")]


def test_hub_folder_downloads_only_that_folder(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(repo_id, *, repo_type, revision, allow_patterns):
        calls.append((repo_id, repo_type, revision, allow_patterns))
        return str(tmp_path / "snap")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert resolve_data_path("hf://org/bench@v2/umaze") == tmp_path / "snap" / "umaze"
    assert calls == [("org/bench", "dataset", "v2", ["umaze/*"])]


def test_hub_file_downloads_one_file_of_a_dataset_repo(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []

    def fake_hf_hub_download(repo_id, *, filename, repo_type, revision):
        calls.append((repo_id, filename, repo_type, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    got = resolve_hub_file("hf://org/tasks@v1/point_maze/easy/task_spec.npz")
    assert got == tmp_path / "point_maze/easy/task_spec.npz"
    assert calls == [("org/tasks", "point_maze/easy/task_spec.npz", "dataset", "v1")]
    assert resolve_hub_file(tmp_path / "local.npz") == tmp_path / "local.npz"
    with pytest.raises(ValueError, match="<file>"):
        resolve_hub_file("hf://org/tasks")
    with pytest.raises(ValueError, match="relative path"):
        resolve_hub_file("hf://org/tasks/../../etc/passwd")


def test_pin_data_path_pins_a_hub_tag_to_its_commit(tmp_path, monkeypatch):
    commit = "a" * 40
    snap = tmp_path / "hub" / "datasets--org--coll" / "snapshots" / commit

    def fake_snapshot_download(repo_id, *, repo_type, revision):
        return str(snap)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert pin_data_path("hf://org/coll@v2") == f"hf://org/coll@{commit}"
    assert pin_data_path("hf://org/coll") == f"hf://org/coll@{commit}"
    assert pin_data_path(tmp_path / "local") == str(tmp_path / "local")


def test_pin_data_path_keeps_the_folder(tmp_path, monkeypatch):
    commit = "a" * 40
    snap = tmp_path / "hub" / "datasets--org--bench" / "snapshots" / commit

    def fake_snapshot_download(repo_id, *, repo_type, revision, allow_patterns):
        return str(snap)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert pin_data_path("hf://org/bench@v2/umaze") == f"hf://org/bench@{commit}/umaze"
    provenance = dataset_provenance("hf://org/bench@v2/umaze", resolved=snap / "umaze")
    assert provenance is not None
    assert provenance["repo"] == "org/bench" and provenance["folder"] == "umaze"
    assert provenance["commit"] == commit


# -- dataset provenance -------------------------------------------------------------


def _snapshot(tmp_path: Path, commit: str) -> Path:
    """A Hub cache snapshot directory: ``snapshots/<commit>`` under the repo's."""
    return tmp_path / "hub" / "datasets--org--coll" / "snapshots" / commit


def test_dataset_provenance_is_none_without_a_data_path():
    assert dataset_provenance(None) is None


def test_hub_provenance_names_the_commit_of_the_snapshot_it_resolved_to(tmp_path):
    snap = _snapshot(tmp_path, "deadbeef")
    assert dataset_provenance("hf://org/coll@v1", resolved=snap) == {
        "path": "hf://org/coll@v1",
        "repo": "org/coll",
        "revision": "v1",
        "commit": "deadbeef",
    }
    # unpinned: no revision to name, still the commit actually trained on
    assert dataset_provenance("hf://org/coll", resolved=snap) == {
        "path": "hf://org/coll",
        "repo": "org/coll",
        "commit": "deadbeef",
    }


def test_hub_provenance_without_a_resolved_snapshot_claims_no_commit(tmp_path):
    assert dataset_provenance("hf://org/coll@v1") == {
        "path": "hf://org/coll@v1",
        "repo": "org/coll",
        "revision": "v1",
    }
    # a resolved directory that is not the cache's snapshots/<commit> layout
    assert dataset_provenance("hf://org/coll@v1", resolved=tmp_path / "plain") == {
        "path": "hf://org/coll@v1",
        "repo": "org/coll",
        "revision": "v1",
    }


def test_local_provenance_reads_the_fetch_record(tmp_path):
    coll = tmp_path / "coll"
    coll.mkdir()
    (coll / FETCH_RECORD).write_text(
        json.dumps({"repo": "org/jepa-agent-coll", "revision": "v2", "commit": "cafe"})
    )
    assert dataset_provenance(coll) == {
        "path": str(coll),
        "repo": "org/jepa-agent-coll",
        "revision": "v2",
        "commit": "cafe",
    }


def test_local_provenance_without_a_fetch_record_is_the_path_alone(tmp_path):
    coll = tmp_path / "coll"
    coll.mkdir()
    assert dataset_provenance(coll) == {"path": str(coll)}


def test_a_malformed_fetch_record_is_treated_as_absent(tmp_path, caplog):
    broken = tmp_path / "broken"
    listed = tmp_path / "listed"  # valid JSON, but not an object
    broken.mkdir()
    listed.mkdir()
    (broken / FETCH_RECORD).write_text("{not json")
    (listed / FETCH_RECORD).write_text("[1, 2]")
    with caplog.at_level("WARNING"):
        assert dataset_provenance(broken) == {"path": str(broken)}
        assert dataset_provenance(listed) == {"path": str(listed)}
    assert len([r for r in caplog.records if "treated as absent" in r.message]) == 2


# -- checksums ------------------------------------------------------------------


def _collection(root: Path) -> None:
    (root / "manifest.json").write_text('{"schema_version": 2}')
    (root / "states").mkdir()
    (root / "states" / "a.bin").write_bytes(b"\x00" * 3000)
    (root / ".cache").mkdir()
    (root / ".cache" / "x").write_text("ignored")


def test_checksums_round_trip_and_detect_changes(tmp_path):
    _collection(tmp_path)
    out = write_checksums(tmp_path)
    assert out == tmp_path / CHECKSUMS
    lines = out.read_text().splitlines()
    assert [line.split("  ")[1] for line in lines] == ["manifest.json", "states/a.bin"]
    assert all(len(line.split("  ")[0]) == 64 for line in lines)
    assert verify_checksums(tmp_path) == []

    (tmp_path / "README.md").write_text("a card added after upload is not an error")
    assert verify_checksums(tmp_path) == []
    (tmp_path / "extra.bin").write_bytes(b"not in the list")
    assert verify_checksums(tmp_path) == ["unlisted: extra.bin"]
    (tmp_path / "extra.bin").unlink()

    (tmp_path / "states" / "a.bin").write_bytes(b"\x01" * 3000)
    assert verify_checksums(tmp_path) == ["altered: states/a.bin"]
    (tmp_path / "states" / "a.bin").unlink()
    assert verify_checksums(tmp_path) == ["missing: states/a.bin"]


def test_checksums_refuse_empty_input_and_malformed_or_empty_lists(tmp_path):
    with pytest.raises(ValueError):
        write_checksums(tmp_path)
    (tmp_path / CHECKSUMS).write_text("nonsense\n")
    with pytest.raises(ValueError):
        hub.read_checksums(tmp_path)
    (tmp_path / CHECKSUMS).write_text("\n")
    assert verify_checksums(tmp_path) == [f"{CHECKSUMS} lists no files"]


# -- fetch ------------------------------------------------------------------------


def _publish(src: Path) -> None:
    src.mkdir(parents=True, exist_ok=True)
    (src / "manifest.json").write_text('{"schema_version": 2, "env_name": "pusht"}')
    (src / "obses.bin").write_bytes(b"frames")
    write_checksums(src)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """A remote repo: snapshot_download copies it into local_dir with the files the real
    one adds (``.gitattributes``, ``.cache/huggingface``), dataset_info names its commit."""
    import huggingface_hub

    repo = tmp_path / "remote"
    _publish(repo)
    calls = []

    def snapshot_download(repo_id, *, repo_type, revision, local_dir):
        calls.append((repo_id, repo_type, revision, Path(local_dir)))
        shutil.copytree(repo, local_dir, dirs_exist_ok=True)
        (Path(local_dir) / ".gitattributes").write_text("*.bin filter=lfs\n")
        (Path(local_dir) / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / ".cache" / "huggingface" / ".gitignore").write_text("*\n")
        return str(local_dir)

    commit = SimpleNamespace(sha="c0ffee")

    class Api:
        def dataset_info(self, repo_id, *, revision=None):
            return SimpleNamespace(private=True, sha=commit.sha)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return SimpleNamespace(repo=repo, calls=calls, commit=commit)


def test_fetch_downloads_the_named_revision_when_the_hub_cannot_be_asked(
    tmp_path, fake_hub, monkeypatch
):
    import huggingface_hub

    class Offline:
        def dataset_info(self, repo_id, *, revision=None):
            raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "HfApi", Offline)
    got = hub.fetch("pushobj", tmp_path / "datasets", revision="v1")
    assert fake_hub.calls[0][2] == "v1"
    assert json.loads((got / FETCH_RECORD).read_text())["commit"] is None


def test_checksum_paths_cannot_leave_the_collection(tmp_path):
    root = tmp_path / "c"
    root.mkdir()
    (tmp_path / "secret").write_text("s")
    bad = ("../secret", "/etc/passwd", "a/../../secret", "a//b", "C:secret", "a\\b", "../gone")
    for rel in bad:
        (root / CHECKSUMS).write_text(f"{'0' * 64}  {rel}\n")
        with pytest.raises(ValueError, match="escapes the collection"):
            verify_checksums(root)
    (root / "link").symlink_to(tmp_path / "secret")
    (root / CHECKSUMS).write_text(f"{hub.sha256_file(tmp_path / 'secret')}  link\n")
    with pytest.raises(ValueError, match="escapes the collection"):
        verify_checksums(root)


def test_a_symlink_loop_is_reported_not_raised(tmp_path):
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    (tmp_path / CHECKSUMS).write_text(f"{'0' * 64}  loop\n")
    # resolve() reports a loop on some platforms and returns the path on others; either
    # way the entry is a problem message, never an exception
    problems = verify_checksums(tmp_path)
    assert len(problems) == 1 and problems[0].split(":")[0] in ("unresolvable", "missing")


def test_fetch_refuses_a_name_that_is_not_a_repo_name(tmp_path, fake_hub):
    for name in ("../escaped", "a/b", ".hidden", "", " x", "a\\b", "a\nb", "café", "a..b"):
        with pytest.raises(ValueError, match="Hub repo name"):
            hub.fetch(name, tmp_path / "datasets", repo="org/repo")
    assert fake_hub.calls == []
    assert not (tmp_path / "datasets").exists()


def test_a_nested_file_named_like_the_list_is_checked(tmp_path):
    _collection(tmp_path)
    nested = tmp_path / "states" / CHECKSUMS
    nested.write_text("looks like a list but is data\n")
    write_checksums(tmp_path)
    assert f"states/{CHECKSUMS}" in hub.read_checksums(tmp_path)
    nested.write_text("altered\n")
    assert verify_checksums(tmp_path) == [f"altered: states/{CHECKSUMS}"]


def test_a_duplicate_checksum_entry_is_refused(tmp_path):
    (tmp_path / "f").write_text("x")
    good = hub.sha256_file(tmp_path / "f")
    (tmp_path / CHECKSUMS).write_text(f"{'0' * 64}  f\n{good}  f\n")
    with pytest.raises(ValueError, match="duplicate checksum entry"):
        verify_checksums(tmp_path)


def test_the_writer_refuses_a_symlinked_directory(tmp_path):
    _collection(tmp_path)
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "f").write_text("x")
    (tmp_path / "frames").symlink_to(tmp_path / "shared", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked directory"):
        write_checksums(tmp_path)
    (tmp_path / "frames").unlink()
    write_checksums(tmp_path)
    (tmp_path / "frames").symlink_to(tmp_path / "shared", target_is_directory=True)
    assert verify_checksums(tmp_path) == ["symlinked directory: frames"]


def test_the_root_card_is_not_listed_but_a_nested_readme_is(tmp_path):
    _collection(tmp_path)
    (tmp_path / "README.md").write_text("hand-written card\n")
    (tmp_path / "states" / "README.md").write_text("data notes\n")
    write_checksums(tmp_path)
    listed = hub.read_checksums(tmp_path)
    assert "README.md" not in listed and "states/README.md" in listed
    (tmp_path / "README.md").write_text("edited on the Hub\n")
    assert verify_checksums(tmp_path) == []


def test_the_writer_refuses_a_line_break_in_a_filename(tmp_path):
    _collection(tmp_path)
    (tmp_path / "states" / "a\nb").write_text("x")
    with pytest.raises(ValueError, match="control character"):
        write_checksums(tmp_path)


def test_the_writer_refuses_what_the_reader_would(tmp_path):
    root = tmp_path / "c"
    root.mkdir()
    _collection(root)
    (tmp_path / "outside").write_text("o")
    (root / "states" / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="leaves the collection"):
        write_checksums(root)
    (root / "states" / "link").unlink()
    (root / "states" / "a\\b").write_text("x")
    with pytest.raises(ValueError, match="escapes the collection"):
        write_checksums(root)


def test_repo_naming():
    assert hub.repo_id("pushobj") == "jepa-agent/pushobj"


def test_fetch_downloads_into_dest_name_verifies_and_records_the_commit(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    got = hub.fetch("pushobj", dest, revision="v1")
    assert got == dest / "pushobj"
    rid = "jepa-agent/pushobj"
    # the download names the commit the tag resolved to, so files and record agree
    assert fake_hub.calls == [(rid, "dataset", "c0ffee", dest / ".pushobj.partial")]
    assert verify_checksums(got) == []
    record = json.loads((got / FETCH_RECORD).read_text())
    assert (record["repo"], record["revision"], record["commit"]) == (rid, "v1", "c0ffee")
    # no staging leftovers, only the lock file
    assert sorted(p.name for p in dest.iterdir()) == [".pushobj.lock", "pushobj"]


def test_fetch_replaces_an_older_copy_and_drops_its_stale_files(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    old.mkdir(parents=True)
    (old / "shapes.pkl").write_bytes(b"from v1")
    (old / "obses.bin").write_bytes(b"old frames")
    write_checksums(old)
    hub.fetch("pushobj", dest)
    assert (old / "obses.bin").read_bytes() == b"frames"
    assert not (old / "shapes.pkl").exists()
    assert sorted(p.name for p in dest.iterdir()) == [".pushobj.lock", "pushobj"]


def test_a_second_fetch_keeps_no_copy_of_the_first(tmp_path, fake_hub):
    """The downloader's own files in the old copy are not local additions: with nothing
    added locally, the old copy is removed, however often the collection is fetched."""
    dest = tmp_path / "datasets"
    for _ in range(3):
        hub.fetch("pushobj", dest)
    assert sorted(p.name for p in dest.iterdir()) == [".pushobj.lock", "pushobj"]


@pytest.mark.parametrize("checksums", [None, ""])
def test_an_old_copy_without_a_checksum_list_stays_aside(tmp_path, fake_hub, checksums):
    """No list, or an empty one: local files cannot be told from the old revision's, so
    nothing of the old copy is deleted."""
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    (old / "task-wrist").mkdir(parents=True)
    (old / "task-wrist" / "video.mp4").write_bytes(b"wrist")
    if checksums is not None:
        (old / CHECKSUMS).write_text(checksums)
    hub.fetch("pushobj", dest)
    assert (old / "obses.bin").read_bytes() == b"frames"
    (aside,) = dest.glob(".pushobj.local-*")
    assert (aside / "task-wrist" / "video.mp4").read_bytes() == b"wrist"
    hub.fetch("pushobj", dest)  # and later fetches go on, keeping nothing more
    assert len(list(dest.glob(".pushobj.local-*"))) == 1


def test_fetch_refuses_a_linked_or_non_directory_destination(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "mine.txt").write_bytes(b"local")
    dest.mkdir()
    (dest / "pushobj").symlink_to(shared, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        hub.fetch("pushobj", dest)
    assert (dest / "pushobj").is_symlink() and (shared / "mine.txt").read_bytes() == b"local"
    (dest / "pushobj").unlink()
    (dest / "pushobj").write_bytes(b"a file")
    with pytest.raises(ValueError, match="not a directory"):
        hub.fetch("pushobj", dest)
    assert fake_hub.calls == [] and sorted(p.name for p in dest.iterdir()) == ["pushobj"]


def test_a_second_fetch_waits_for_the_first(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    dest.mkdir()
    held = hub.lock_beside(dest / "pushobj")  # a fetch in progress holds this lock
    second = threading.Thread(target=hub.fetch, args=("pushobj", dest))
    second.start()
    second.join(timeout=0.5)
    assert second.is_alive() and fake_hub.calls == []  # waiting, staging untouched
    os.close(held)
    second.join(timeout=30)
    assert not second.is_alive() and verify_checksums(dest / "pushobj") == []


def test_fetch_says_when_kept_additions_come_from_another_revision(tmp_path, fake_hub, caplog):
    dest = tmp_path / "datasets"
    got = hub.fetch("pushobj", dest)
    (got / "task-wrist").mkdir()
    (got / "task-wrist" / "video.mp4").write_bytes(b"wrist")
    with caplog.at_level("WARNING"):
        hub.fetch("pushobj", dest)  # the same commit: the view still matches its source
    assert not any("previous revision" in r.message for r in caplog.records)
    fake_hub.commit.sha = "decaf"
    with caplog.at_level("WARNING"):
        hub.fetch("pushobj", dest)
    assert any("previous revision" in r.message for r in caplog.records)
    assert (got / "task-wrist" / "video.mp4").read_bytes() == b"wrist"


def test_fetch_keeps_what_was_added_to_the_old_copy_locally(tmp_path, fake_hub):
    """A wrist view rendered beside a fetched collection, and a cache inside a split, are
    not the Hub's: a later fetch moves them into the new copy instead of deleting them.
    Files the old revision listed still go."""
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    (old / "task" / "play" / "train").mkdir(parents=True)
    (old / "task" / "play" / "train" / "data.parquet").write_bytes(b"listed")
    (old / "shapes.pkl").write_bytes(b"from v1")
    write_checksums(old)
    (old / "task" / "play-wrist" / "train").mkdir(parents=True)  # rendered locally
    (old / "task" / "play-wrist" / "train" / "video.mp4").write_bytes(b"wrist")
    (old / "task" / "play" / "train" / ".frames").mkdir()  # a cache built locally
    (old / "task" / "play" / "train" / ".frames" / "frames.npy").write_bytes(b"cache")
    hub.fetch("pushobj", dest)
    assert (old / "obses.bin").read_bytes() == b"frames"  # the new revision
    assert (
        not (old / "shapes.pkl").exists()
        and not (old / "task" / "play" / "train" / "data.parquet").exists()
    )
    assert (old / "task" / "play-wrist" / "train" / "video.mp4").read_bytes() == b"wrist"
    assert (old / "task" / "play" / "train" / ".frames" / "frames.npy").read_bytes() == b"cache"


def test_a_local_directory_the_new_revision_also_has_is_merged(tmp_path, fake_hub):
    (fake_hub.repo / "extra").mkdir()  # the new revision adds extra/
    (fake_hub.repo / "extra" / "theirs.txt").write_bytes(b"new")
    write_checksums(fake_hub.repo)
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    old.mkdir(parents=True)
    (old / "shapes.pkl").write_bytes(b"from v1")
    write_checksums(old)
    (old / "extra").mkdir()  # added locally to the old copy, beside the same name
    (old / "extra" / "mine.txt").write_bytes(b"local")
    (old / "obses.bin").write_bytes(b"local, at a path the new revision holds")
    hub.fetch("pushobj", dest)
    assert (old / "extra" / "mine.txt").read_bytes() == b"local"
    assert (old / "extra" / "theirs.txt").read_bytes() == b"new"
    assert (old / "obses.bin").read_bytes() == b"frames"  # the new revision's file wins


def test_local_files_the_new_revision_has_no_room_for_stay_aside(tmp_path, fake_hub):
    """The new revision holds a file where a local addition sat: it is kept aside, not
    deleted, and later fetches go on."""
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    (old / "obses.bin").mkdir(parents=True)  # a folder then, a file in the new revision
    (old / "obses.bin" / "listed.txt").write_bytes(b"listed")
    write_checksums(old)
    (old / "obses.bin" / "mine.txt").write_bytes(b"local")
    hub.fetch("pushobj", dest)
    assert (old / "obses.bin").read_bytes() == b"frames"
    (aside,) = dest.glob(".pushobj.local-*")
    assert (aside / "obses.bin" / "mine.txt").read_bytes() == b"local"
    hub.fetch("pushobj", dest)  # nothing left to settle: a later fetch goes through


def test_verify_leaves_out_a_collection_written_beside_the_listed_ones(tmp_path):
    _collection(tmp_path)
    write_checksums(tmp_path)
    (tmp_path / "states-wrist").mkdir()  # a rendered sibling, its own collection
    (tmp_path / "states-wrist" / "manifest.json").write_text("{}")
    (tmp_path / "states-wrist" / "video.mp4").write_bytes(b"wrist")
    assert verify_checksums(tmp_path, local_collections=True) == []
    (tmp_path / "stray.bin").write_bytes(b"x")  # anything else is still reported
    assert verify_checksums(tmp_path, local_collections=True) == ["unlisted: stray.bin"]
    # a download is checked whole: an unlisted collection in it is not trusted
    assert "unlisted: states-wrist/video.mp4" in verify_checksums(tmp_path)


def test_a_download_with_an_unlisted_collection_fails_verification(tmp_path, fake_hub):
    (fake_hub.repo / "smuggled").mkdir()
    (fake_hub.repo / "smuggled" / "manifest.json").write_text("{}")
    (fake_hub.repo / "smuggled" / "data.bin").write_bytes(b"unchecked")
    with pytest.raises(RuntimeError, match=r"unlisted: smuggled/data\.bin"):
        hub.fetch("pushobj", tmp_path / "datasets")


def test_a_local_directory_where_a_listed_file_was_is_kept(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    old.mkdir(parents=True)
    (old / "shapes.pkl").write_bytes(b"from v1")
    write_checksums(old)
    (old / "shapes.pkl").unlink()  # replaced locally by a directory of local files
    (old / "shapes.pkl").mkdir()
    (old / "shapes.pkl" / "mine.txt").write_bytes(b"local")
    hub.fetch("pushobj", dest)
    assert (old / "shapes.pkl" / "mine.txt").read_bytes() == b"local"


def test_a_malformed_old_checksum_list_keeps_the_old_copy_aside(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    old.mkdir(parents=True)
    (old / "mine.txt").write_bytes(b"local")
    (old / "checksums.sha256").write_text("not a checksum line\n")
    hub.fetch("pushobj", dest)
    (aside,) = dest.glob(".pushobj.local-*")  # nothing told apart, nothing deleted
    assert (aside / "mine.txt").read_bytes() == b"local"
    hub.fetch("pushobj", dest)  # and later fetches go on


def test_a_fetch_stopped_mid_replacement_loses_no_local_file(tmp_path, fake_hub):
    """Stopped after the old copy moved aside: the next fetch puts it back, or hands its
    local additions to the new copy, instead of deleting them."""
    dest = tmp_path / "datasets"
    aside = dest / ".pushobj.replaced"
    (aside / "task").mkdir(parents=True)
    (aside / "task" / "data.parquet").write_bytes(b"listed")
    write_checksums(aside)
    (aside / "task-wrist").mkdir()
    (aside / "task-wrist" / "video.mp4").write_bytes(b"wrist")  # rendered locally
    hub.fetch("pushobj", dest)
    assert (dest / "pushobj" / "task-wrist" / "video.mp4").read_bytes() == b"wrist"
    assert not (dest / "pushobj" / "task").exists()  # the old revision's files are gone
    assert sorted(p.name for p in dest.iterdir()) == [".pushobj.lock", "pushobj"]


def test_fetch_fails_loudly_and_keeps_the_old_copy_on_a_corrupt_download(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    old = dest / "pushobj"
    old.mkdir(parents=True)
    (old / "obses.bin").write_bytes(b"old frames")
    (fake_hub.repo / "obses.bin").write_bytes(
        b"not the frames"
    )  # the list still names the original
    with pytest.raises(RuntimeError, match=r"altered: obses\.bin"):
        hub.fetch("pushobj", dest)
    assert (old / "obses.bin").read_bytes() == b"old frames"
    assert sorted(p.name for p in dest.iterdir()) == [".pushobj.lock", "pushobj"]


def test_fetch_refuses_a_repo_without_checksums_unless_allowed(tmp_path, fake_hub, caplog):
    (fake_hub.repo / CHECKSUMS).unlink()
    with pytest.raises(RuntimeError, match="allow-unverified"):
        hub.fetch("pushobj", tmp_path / "datasets")
    assert not (tmp_path / "datasets" / "pushobj").exists()
    with caplog.at_level("WARNING"):
        got = hub.fetch("pushobj", tmp_path / "datasets", require_checksums=False)
    assert got.is_dir() and any("nothing to verify" in r.message for r in caplog.records)


# -- push -------------------------------------------------------------------------


class _FakeApi:
    """Records calls; ``existing`` is what dataset_info/model_info reports
    (None = not found). ``uploaded`` holds the bytes of each file in the
    folder the last upload was given."""

    existing: ClassVar[SimpleNamespace | None] = None
    calls: ClassVar[list] = []
    uploaded: ClassVar[dict[str, bytes]] = {}

    def _info(self):
        from unittest.mock import MagicMock

        from huggingface_hub.errors import RepositoryNotFoundError

        if self.existing is None:
            raise RepositoryNotFoundError("nope", response=MagicMock(status_code=404))
        return self.existing

    def dataset_info(self, repo_id, *, revision=None):
        return self._info()

    def model_info(self, repo_id, *, revision=None):
        return self._info()

    def create_repo(self, repo_id, *, repo_type, private):
        self.calls.append(("create", repo_id, repo_type, private))

    remote_files: ClassVar[list[str]] = []
    upload_kwargs: ClassVar[dict] = {}

    def list_repo_files(self, repo_id, *, repo_type):
        return list(self.remote_files)

    def upload_folder(self, *, folder_path, repo_id, repo_type, commit_message, **kw):
        self.calls.append(("upload", Path(folder_path), repo_id, repo_type, commit_message))
        type(self).uploaded = {
            p.relative_to(folder_path).as_posix(): p.read_bytes()
            for p in sorted(Path(folder_path).rglob("*"))
            if p.is_file()
        }
        type(self).upload_kwargs = kw
        return SimpleNamespace(oid="abc123")


@pytest.fixture
def fake_api(monkeypatch):
    import huggingface_hub

    _FakeApi.existing = None
    _FakeApi.calls = []
    _FakeApi.remote_files = []
    _FakeApi.uploaded = {}
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    return _FakeApi


def test_the_card_refuses_a_license_the_hub_does_not_know():
    for bad in ("mit\nprivate: true", "MIT OR Apache-2.0", "", " mit", "-x", "mit-ish", "MIT"):
        with pytest.raises(ValueError, match="license ids"):
            hub.dataset_card("pushobj", bad, "org/repo", None)
    assert "license: cc-by-4.0" in hub.dataset_card("pushobj", "cc-by-4.0", "org/repo", None)


def test_push_writes_checksums_and_card_then_creates_and_uploads(tmp_path, fake_api):
    src = tmp_path / "pushobj"
    src.mkdir()
    (src / "manifest.json").write_text('{"schema_version": 2, "env_name": "pushobj"}')
    (src / "obses.bin").write_bytes(b"frames")
    assert hub.push(src, "pushobj", "cc-by-4.0") == "abc123"
    assert verify_checksums(src) == []
    card = (src / "README.md").read_text()
    rid = "jepa-agent/pushobj"
    assert card.startswith("---\nlicense: cc-by-4.0\n")
    assert "Environment: `pushobj`." in card and f"hf://{rid}@" in card
    assert "fetch pushobj`" in card  # the default repo needs no --repo
    assert fake_api.calls == [
        ("create", rid, "dataset", True),
        ("upload", src, rid, "dataset", "pushobj: upload"),
    ]


def test_push_card_names_a_custom_repo_and_keeps_an_existing_card(tmp_path, fake_api):
    src = tmp_path / "coll"
    src.mkdir()
    (src / "obses.bin").write_bytes(b"frames")
    assert "--repo me/coll" in hub.dataset_card("coll", "mit", "me/coll", None)
    (src / "README.md").write_text("---\nlicense: mit\n---\nhand-written\n")
    hub.push(src, "coll", "cc-by-4.0", repo="me/coll", private=False)
    assert (src / "README.md").read_text().endswith("hand-written\n")
    assert fake_api.calls[0] == ("create", "me/coll", "dataset", False)


def test_push_refuses_a_name_fetch_would_refuse(tmp_path, fake_api):
    _publish(tmp_path / "src")
    with pytest.raises(ValueError, match="Hub repo name"):
        hub.push(tmp_path / "src", "../escaped", "mit")
    assert fake_api.calls == []


def test_push_checks_the_license_even_when_a_card_exists(tmp_path, fake_api):
    _publish(tmp_path / "src")
    (tmp_path / "src" / "README.md").write_text("---\nlicense: mit\n---\nexisting card\n")
    with pytest.raises(ValueError, match="license ids"):
        hub.push(tmp_path / "src", "pushobj", "MIT OR Apache-2.0")
    assert fake_api.calls == []


def test_push_skips_hidden_files_and_deletes_stale_remote_files(tmp_path, fake_api):
    src = tmp_path / "src"
    _publish(src)
    (src / ".env").write_text("secret")
    fake_api.existing = SimpleNamespace(private=True, sha="s")
    remote = ["obses.bin", "old.bin", "README.md", ".gitattributes", "checksums.sha256"]
    fake_api.remote_files = remote
    hub.push(src, "pushobj", "mit")
    kw = fake_api.upload_kwargs
    assert kw["ignore_patterns"] == [".*", "**/.*"]
    assert kw["delete_patterns"] == ["old.bin"]
    assert ".env" not in hub.read_checksums(src)


def test_push_refuses_an_existing_public_repo_unless_public_is_intended(tmp_path, fake_api):
    src = tmp_path / "coll"
    src.mkdir()
    (src / "obses.bin").write_bytes(b"frames")
    fake_api.existing = SimpleNamespace(private=False, sha="s")
    with pytest.raises(RuntimeError, match="public"):
        hub.push(src, "coll", "mit")
    assert fake_api.calls == []
    hub.push(src, "coll", "mit", private=False)
    assert [c[0] for c in fake_api.calls] == ["upload"]  # exists: no create


# -- the Hub's model-file metadata --------------------------------------------------


def a_model_info(monkeypatch, siblings) -> list[tuple]:
    """The model-repo side of the Hub: ``model_info`` answers the repo's
    commit and, asked with ``files_metadata``, the file list it was given."""
    import huggingface_hub

    calls = []

    class Api:
        def auth_check(self, repo_id, *, repo_type=None):
            pass

        def model_info(self, repo_id, *, revision=None, files_metadata=False):
            calls.append((repo_id, revision, files_metadata))
            if files_metadata:
                return SimpleNamespace(sha="c" * 40, siblings=list(siblings))
            return SimpleNamespace(sha="c" * 40)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    return calls


def test_lfs_sha256_reads_the_digest_the_hub_records(monkeypatch):
    """The sha256 of a repo's LFS file as the Hub itself records it, read from
    the repo's file metadata at the named revision — what bench checks a
    checkpoint pin against at submit, with nothing downloaded."""
    digest = "d" * 64
    calls = a_model_info(
        monkeypatch,
        [
            SimpleNamespace(rfilename="config.json", lfs=None),
            SimpleNamespace(rfilename=WEIGHTS_FILE, lfs=SimpleNamespace(sha256=digest)),
        ],
    )
    assert hub.lfs_sha256("org/m", "c" * 40, WEIGHTS_FILE) == digest
    assert calls == [("org/m", "c" * 40, True)]


@pytest.mark.parametrize(
    "siblings",
    [
        [],  # the repo holds nothing but its metadata
        [SimpleNamespace(rfilename="other.bin", lfs=SimpleNamespace(sha256="d" * 64))],
    ],
)
def test_lfs_sha256_refuses_a_file_the_repo_does_not_hold(monkeypatch, siblings):
    a_model_info(monkeypatch, siblings)
    with pytest.raises(ValueError, match=f"holds no {WEIGHTS_FILE}"):
        hub.lfs_sha256("org/m", "c" * 40, WEIGHTS_FILE)


def test_lfs_sha256_refuses_a_file_that_is_not_lfs_tracked(monkeypatch):
    a_model_info(monkeypatch, [SimpleNamespace(rfilename=WEIGHTS_FILE, lfs=None)])
    with pytest.raises(ValueError, match="not LFS-tracked"):
        hub.lfs_sha256("org/m", "c" * 40, WEIGHTS_FILE)


# -- exported models ----------------------------------------------------------------


DINO_MODEL = {
    "encoder": {
        "_target_": "jepa_agent.models.encoders.ProjectedDinoV2Encoder",
        "name": "dinov2_vits14",
        "projector": {"_target_": "jepa_agent.models.encoders.ChannelProjector"},
    },
    "predictor": {"num_hist": 2},
}
RESNET_MODEL = {
    "encoder": {"_target_": "jepa_agent.models.encoders.ResNet18Encoder", "pretrained": True},
    "predictor": {"num_hist": 2},
}
TWO_VIEW_MODEL = {  # the shape of model/encoder=dino_2view_pool2
    "encoder": {
        "_target_": "jepa_agent.models.encoders.ConcatEncoder",
        "channels": {"side": 3, "wrist": 3},
        "fusion": "token",
        "encoder": {
            "_target_": "jepa_agent.models.encoders.GridPool",
            "pool": 2,
            "encoder": {
                "_target_": "jepa_agent.models.encoders.DinoV2Encoder",
                "name": "dinov2_vits14",
                "feature_key": "x_norm_patchtokens",
            },
        },
    },
    "predictor": {"num_hist": 2},
}


def an_export(root: Path, *, model: dict = DINO_MODEL, dataset: dict | None = None) -> Path:
    """A complete export directory: both files, config.json's sha256 matching."""
    root.mkdir(parents=True, exist_ok=True)
    (root / WEIGHTS_FILE).write_bytes(b"weights")
    config = {
        "format_version": 1,
        "jepa_agent_version": "0.1.0",
        "model": model,
        "action_dim": 2,
        "proprio_dim": 2,
        "sha256": {WEIGHTS_FILE: hub.sha256_file(root / WEIGHTS_FILE)},
        "checkpoint": {
            "sha256": "0" * 64,
            "env": "point_maze",
            "epoch": 3,
            "frameskip": 2,
            "git_commit": "1" * 40,
            "dataset": dataset
            if dataset is not None
            else {"repo": "org/jepa-agent-point-maze", "commit": "2" * 40},
        },
    }
    (root / CONFIG_FILE).write_text(json.dumps(config))
    return root


def test_push_model_uploads_exactly_three_files_to_a_private_model_repo(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    (src / "notes.txt").write_text("not part of the export")
    (src / ".env").write_text("secret")
    name = "pointmaze-dino_channel-base"
    assert hub.push_model(src, name, "mit") == "abc123"
    rid = "jepa-agent/pointmaze-dino_channel-base"
    create, upload = fake_api.calls
    assert create == ("create", rid, "model", True)  # private by default, like dataset push
    assert upload[0] == "upload" and upload[2:] == (rid, "model", f"{name}: upload")
    stage = Path(upload[1])  # a private staging copy, not the live directory
    assert stage.name.startswith(f".{src.name}.") and stage.parent != src.parent
    kw = fake_api.upload_kwargs
    assert kw["allow_patterns"] == sorted([WEIGHTS_FILE, CONFIG_FILE, CARD])
    assert kw["delete_patterns"] is None
    assert set(fake_api.uploaded) == {WEIGHTS_FILE, CONFIG_FILE, CARD}  # exactly three
    assert sorted(p.name for p in src.parent.iterdir()) == [src.name]  # no staging leftovers
    assert not (src / CARD).exists()  # nothing is written into the export itself


def test_push_model_takes_a_repo_outside_the_default_org(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    hub.push_model(src, "umaze-svreg", "mit", repo="other-org/r1-umaze-svreg")
    create, upload = fake_api.calls
    assert create == ("create", "other-org/r1-umaze-svreg", "model", True)
    assert upload[2] == "other-org/r1-umaze-svreg"
    assert b"hf://other-org/r1-umaze-svreg@<revision>" in fake_api.uploaded[CARD]
    with pytest.raises(ValueError, match="<org>/<name>"):
        hub.push_model(src, "umaze-svreg", "mit", repo="a/b/c")


def test_push_model_uploads_the_verified_staging_copy_not_the_live_directory(
    tmp_path, fake_api, monkeypatch
):
    """A re-export running while the push runs cannot put files from two
    exports in one repo: what is verified is the staging copy, so weights
    from one export beside a config from another refuse the push."""
    src = an_export(tmp_path / "export")
    real_copy2 = shutil.copy2

    def copy2(old, new, **kwargs):
        real_copy2(old, new, **kwargs)
        if Path(old).name == WEIGHTS_FILE:  # the weights landed; re-export the source
            (src / WEIGHTS_FILE).write_bytes(b"retrained")
            config = json.loads((src / CONFIG_FILE).read_text())
            config["sha256"][WEIGHTS_FILE] = hub.sha256_file(src / WEIGHTS_FILE)
            config["checkpoint"]["epoch"] = 4
            (src / CONFIG_FILE).write_text(json.dumps(config))

    monkeypatch.setattr(shutil, "copy2", copy2)
    with pytest.raises(ValueError, match=rf"altered: {WEIGHTS_FILE}"):
        hub.push_model(src, "m", "mit")
    assert fake_api.calls == []  # nothing was created or uploaded
    assert sorted(p.name for p in src.parent.iterdir()) == [src.name]  # no staging leftover


def test_push_model_stages_where_it_can_write_when_the_export_parent_is_read_only(
    tmp_path, fake_api, monkeypatch
):
    """The shared benchmark artifacts can be a read-only mount: the staging
    copy goes in the default temp location (``$TMPDIR``), which a push can
    always write, and nothing is written beside the export either way."""
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setenv("TMPDIR", str(staging))
    monkeypatch.setattr(tempfile, "tempdir", None)  # mkdtemp re-reads TMPDIR
    src = an_export(tmp_path / "export")
    mode = tmp_path.stat().st_mode & 0o777
    tmp_path.chmod(0o555)  # the read-only artifacts directory
    try:
        assert hub.push_model(src, "m", "mit") == "abc123"
        assert set(fake_api.uploaded) == {WEIGHTS_FILE, CONFIG_FILE, CARD}
    finally:
        tmp_path.chmod(mode)
    upload = next(call for call in fake_api.calls if call[0] == "upload")
    assert Path(upload[1]).is_relative_to(staging)  # staged in the default temp location
    assert sorted(p.name for p in tmp_path.iterdir()) == ["export", "staging"]


def test_push_model_keeps_an_existing_repo_and_deletes_its_stale_files(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    fake_api.existing = SimpleNamespace(private=True, sha="s")
    fake_api.remote_files = ["old.bin", ".gitattributes", CARD, WEIGHTS_FILE, CONFIG_FILE]
    hub.push_model(src, "m", "mit")
    assert [c[0] for c in fake_api.calls] == ["upload"]  # exists: no create
    assert fake_api.upload_kwargs["delete_patterns"] == ["old.bin"]


def test_push_model_refuses_an_existing_public_repo_unless_public_is_intended(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    fake_api.existing = SimpleNamespace(private=False, sha="s")
    with pytest.raises(RuntimeError, match="public"):
        hub.push_model(src, "m", "mit")
    assert fake_api.calls == []
    hub.push_model(src, "m", "mit", private=False)
    assert [c[0] for c in fake_api.calls] == ["upload"]


def test_push_model_refuses_an_incomplete_export(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    (src / WEIGHTS_FILE).unlink()
    with pytest.raises(ValueError, match="not a complete export"):
        hub.push_model(src, "m", "mit")
    (src / WEIGHTS_FILE).write_bytes(b"weights")
    (src / CONFIG_FILE).write_text("{\n")  # unreadable JSON is the same refusal
    with pytest.raises(ValueError, match="not a complete export"):
        hub.push_model(src, "m", "mit")
    assert fake_api.calls == []


def test_push_model_refuses_a_digest_config_json_does_not_record(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    (src / WEIGHTS_FILE).write_bytes(b"retrained")  # the list still names the original
    with pytest.raises(ValueError, match=rf"altered: {WEIGHTS_FILE}"):
        hub.push_model(src, "m", "mit")
    config = json.loads((src / CONFIG_FILE).read_text())
    del config["sha256"]  # an export from before the map existed
    (src / CONFIG_FILE).write_text(json.dumps(config))
    with pytest.raises(ValueError, match=f"records no sha256 for {WEIGHTS_FILE}"):
        hub.push_model(src, "m", "mit")
    assert fake_api.calls == []


def test_push_model_keeps_the_order_of_a_concat_encoders_parts(tmp_path, fake_api):
    """The config.json that leaves keeps the model config's key order, as the export
    wrote it: the views listed wrist first stay wrist first, not sorted to side first."""
    model = json.loads(json.dumps(TWO_VIEW_MODEL))
    model["encoder"]["channels"] = {"wrist": 3, "side": 3}
    hub.push_model(an_export(tmp_path / "export", model=model), "m", "mit")
    published = json.loads(fake_api.uploaded[CONFIG_FILE])
    assert list(published["model"]["encoder"]["channels"]) == ["wrist", "side"]


def test_push_model_checks_every_backbone_name_the_card_quotes(tmp_path, fake_api):
    """The card names the encoders nested under a ConcatEncoder or GridPool too, so a
    nested backbone name is checked like the top-level one."""
    model = json.loads(json.dumps(TWO_VIEW_MODEL))
    model["encoder"]["encoder"]["encoder"]["name"] = "dinov2_vits14 (patched)"
    with pytest.raises(ValueError, match="backbone name must be a Python identifier"):
        hub.push_model(an_export(tmp_path / "export", model=model), "m", "mit")
    assert fake_api.calls == []


def test_push_model_refuses_a_bad_name_and_a_bad_license(tmp_path, fake_api):
    src = an_export(tmp_path / "export")
    for name in ("../escaped", "a/b", ".hidden", "", " x", "a\\b", "a\nb", "a..b"):
        with pytest.raises(ValueError, match="Hub repo name"):
            hub.push_model(src, name, "mit")
    with pytest.raises(ValueError, match="license ids"):
        hub.push_model(src, "m", "MIT OR Apache-2.0")
    with pytest.raises(ValueError, match="license ids"):
        hub.push_model(src, "m", "mit\nprivate: true")
    assert fake_api.calls == []


def test_push_model_generates_the_card_from_the_staged_config(tmp_path, fake_api):
    """The card is derived, not curated: it is generated from the staged
    config.json on every push, so it cannot drift from what is uploaded (and
    a card left in the export directory is ignored, not uploaded)."""
    src = an_export(tmp_path / "export")
    (src / CARD).write_text("---\nlicense: mit\n---\nstale card\n")
    hub.push_model(src, "m", "cc-by-4.0")
    card = fake_api.uploaded[CARD].decode()
    assert "stale" not in card and card.startswith("---\nlicense: cc-by-4.0\n")
    assert (src / CARD).read_text().endswith("stale card\n")  # the export keeps its own


def test_push_model_publishes_no_local_training_path(tmp_path, fake_api):
    """A local dataset is published as its name alone — its last path
    component — in the card and in the uploaded config.json, never its path;
    the export's own config keeps what it recorded."""
    src = an_export(tmp_path / "export", dataset={"path": "/scratch/netid/datasets/point_maze"})
    hub.push_model(src, "m", "mit")
    card = fake_api.uploaded[CARD].decode()
    config_text = fake_api.uploaded[CONFIG_FILE].decode()
    assert "Training data: local dataset `point_maze`." in card
    assert json.loads(config_text)["checkpoint"]["dataset"] == {"local": "point_maze"}
    for text in (card, config_text):
        assert "/scratch" not in text and "netid" not in text
    assert json.loads((src / CONFIG_FILE).read_text())["checkpoint"]["dataset"] == {
        "path": "/scratch/netid/datasets/point_maze"
    }


def test_push_model_keeps_a_fetched_collections_repo_and_drops_its_path(tmp_path, fake_api):
    """A dataset fetched from the Hub is named by its repo and commit, which
    travel in place of the local path it was fetched to."""
    dataset = {
        "path": "/scratch/netid/datasets/point_maze",
        "repo": "org/jepa-agent-point-maze",
        "revision": "v1",
        "commit": "2" * 40,
    }
    src = an_export(tmp_path / "export", dataset=dataset)
    hub.push_model(src, "m", "mit")
    card = fake_api.uploaded[CARD].decode()
    config_text = fake_api.uploaded[CONFIG_FILE].decode()
    assert "Training data: `org/jepa-agent-point-maze` at commit `" + "2" * 40 in card
    assert json.loads(config_text)["checkpoint"]["dataset"] == {
        "repo": "org/jepa-agent-point-maze",
        "revision": "v1",
        "commit": "2" * 40,
    }
    assert "/scratch" not in card and "/scratch" not in config_text


def test_push_model_publishes_the_normalization_statistics_and_refuses_bad_ones(tmp_path, fake_api):
    """An export's norm_stats (six named lists of finite floats) are published;
    an extra key, a string, a NaN or an infinity refuses the push."""
    src = an_export(tmp_path / "export")
    config = json.loads((src / CONFIG_FILE).read_text())
    stats = {
        "action_mean": [0.1, 0.2],
        "action_std": [1.0, 2.0],
        "state_mean": [0.0, 0.0],
        "state_std": [1.0, 1.0],
        "proprio_mean": [0.0, 0.0],
        "proprio_std": [1.0, 1.0],
    }
    config["norm_stats"] = stats
    (src / CONFIG_FILE).write_text(json.dumps(config))
    hub.push_model(src, "m", "mit")
    published = json.loads(fake_api.uploaded[CONFIG_FILE].decode())
    assert published["norm_stats"] == stats
    for bad in (
        {**stats, "extra": [1.0]},
        {**stats, "action_std": ["1.0", "2.0"]},
        {**stats, "action_std": [float("nan"), 1.0]},
        {**stats, "action_std": [float("inf"), 1.0]},
        {**stats, "action_std": []},
        {**stats, "action_std": [True, False]},
    ):
        config["norm_stats"] = bad
        (src / CONFIG_FILE).write_text(json.dumps(config))
        with pytest.raises(ValueError, match="norm_stats"):
            hub.push_model(src, "m", "mit")


def test_push_model_refuses_values_that_cannot_be_published(tmp_path, fake_api):
    """The published fields are validated, not blocklisted: a value that is
    not one plain token refuses the push — a path wherever it lives (/mnt,
    /tmp, a relative directory), Markdown structure the card would quote, a
    provenance integer that is not one — and so does a value that is not what
    its field holds: a version that is not a version, a backbone name that is
    not an identifier, a hydra target that is not a class path."""
    src = an_export(tmp_path / "export")
    pristine = (src / CONFIG_FILE).read_text()

    def refuse(mutate, match):
        config = json.loads(pristine)
        mutate(config)
        (src / CONFIG_FILE).write_text(json.dumps(config))
        with pytest.raises(ValueError, match=match):
            hub.push_model(src, "m", "mit")

    for env in (
        "/mnt/private/alice/run",  # not under /scratch, $HOME or ~: no blocklist catches it
        "/tmp/point_maze",
        "envs/point_maze",
        "point maze",
        "point_maze`\n## Injected",  # the card quotes the env
    ):
        refuse(lambda config, env=env: config["checkpoint"].update(env=env), match="env")

    for local in ("/mnt/private/alice/datasets/point_maze", "datasets/point_maze", ".."):
        refuse(
            lambda config, local=local: config["checkpoint"].update(dataset={"local": local}),
            match="local name",
        )
    refuse(
        lambda config: config["checkpoint"].update(dataset={"repo": "org/jepa-agent-m/x"}),
        match="<org>/<name>",
    )
    refuse(
        lambda config: config["checkpoint"].update(dataset={"revision": "v1"}),  # no repo
        match="but no repo",
    )
    for recorded_version in (
        "0.1.0 (scratch)",
        "latest",
        "hf_FAKEabcdefghijklmnopqrstuvwxyz123456",
    ):
        refuse(
            lambda config, v=recorded_version: config.update(jepa_agent_version=v),
            match="version",
        )
    for name in ("envs/point_maze", "stop-grad", "dinov2-vits14", "/scratch/netid/dinov2"):
        refuse(
            lambda config, n=name: config["model"]["encoder"].update(name=n),
            match="backbone name",
        )
    refuse(
        lambda config: config["model"]["encoder"].update(
            _target_="jepa_agent.models.encoders.Dino-V2Encoder"
        ),
        match="class path",
    )
    refuse(
        lambda config: config["model"]["predictor"].update(
            _target_="jepa_agent.models.predictors.9ViTPredictor"
        ),
        match="class path",
    )
    # the same rule the load applies: a target outside the package is code the
    # loader would run, so the push refuses it first
    refuse(
        lambda config: config["model"]["encoder"].update(_target_="os.system"),
        match="jepa_agent package",
    )
    refuse(
        lambda config: config["model"]["predictor"].update(mode="/tmp/point_maze"),
        match="model.predictor.mode",
    )
    refuse(lambda config: config["checkpoint"].update(git_commit="main"), match="git commit")
    refuse(lambda config: config["checkpoint"].update(epoch="3"), match="epoch")
    refuse(lambda config: config.update(action_dim="two"), match="action_dim")
    refuse(lambda config: config.update(format_version=2), match="format_version")
    assert fake_api.calls == []  # every refusal came before any create or upload
    assert sorted(p.name for p in src.parent.iterdir()) == [src.name]  # no staging leftovers


def test_push_model_refuses_secret_shaped_values(tmp_path, fake_api):
    """The model node is published as it stands — ``build_jepa_wm`` needs its
    shape — so a credential planted in any of its fields survives field
    validation; the scan over the bytes about to leave is what refuses it, in a
    plain model-config field and in the encoder name the card quotes into
    both files."""
    shapes = (
        ("hf_FAKEabcdefghijklmnopqrstuvwxyz123456", "Hugging Face token"),
        ("sk-FAKEabcdefghijklmnopqrstuvwxyz123456", "API key"),
        ("ghp_FAKEabcdefghijklmnopqrstuvwxyz123456", "GitHub token"),
        ("AKIAFAKEABCDEFGHIJKLM", "access key"),
        ("-----BEGIN", "key block"),
        ("qwertyuiopasdfghjklzxcvbnmQWERTYUIOPASDFGHJK", "high-entropy"),
    )
    src = an_export(tmp_path / "export")
    pristine = (src / CONFIG_FILE).read_text()

    def refuse(mutate, match):
        config = json.loads(pristine)
        mutate(config)
        (src / CONFIG_FILE).write_text(json.dumps(config))
        with pytest.raises(ValueError, match=match):
            hub.push_model(src, "m", "mit")

    for secret, what in shapes:
        refuse(lambda config, s=secret: config["model"].update(api_token=s), match=what)
    for secret, what in shapes:
        # a shape with a separator is not an identifier, so the backbone check
        # refuses it first; the identifier-shaped ones reach the scan, which
        # refuses them in the config and the card alike
        match = what if secret.isidentifier() else "backbone name"
        refuse(
            lambda config, s=secret: config["model"]["encoder"].update(name=s),
            match=match,
        )
    assert fake_api.calls == []  # every refusal came before any create or upload
    assert sorted(p.name for p in src.parent.iterdir()) == [src.name]  # no staging leftovers


def test_the_secret_scan_refuses_credential_shapes_wherever_they_sit(tmp_path):
    """The scan is the backstop over the exact bytes about to leave the
    machine: every credential shape refuses the push wherever in the bytes it
    sits, while the digests and commits the config records — the one
    high-entropy content these files legitimately carry — pass, and a digest
    the config does not record does not."""
    config = hub._published_config(
        json.loads((an_export(tmp_path / "e") / CONFIG_FILE).read_text())
    )
    files = {
        CARD: hub.model_card("m", "mit", "org/jepa-agent-m", config),
        CONFIG_FILE: json.dumps(config, indent=2, sort_keys=True),
    }
    hub._refuse_secrets(files, config)  # a clean export carries nothing secret-shaped
    for bad in (
        "hf_FAKEabcdefghijklmnopqrstuvwxyz123456",
        "sk-FAKEabcdefghijklmnopqrstuvwxyz123456",
        "gho_FAKEabcdefghijklmnopqrstuvwxyz123456",
        "ghs_FAKEabcdefghijklmnopqrstuvwxyz123456",
        "AKIAFAKEABCDEFGHIJKLM",
        "-----BEGIN PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "qwertyuiopasdfghjklzxcvbnmQWERTYUIOPASDFGHJK",
        "c" * 41,  # not one of the digests or commits this config records
        "d" * 64,  # digest-shaped, but not a recorded one
    ):
        with pytest.raises(ValueError, match=r"looks like|high-entropy"):
            hub._refuse_secrets({CARD: f"trained with {bad}."}, config)


def test_the_version_must_be_a_real_one():
    """The recorded package version is validated as a version, not as a
    token: what ``jepa_agent.__version__`` — and any canonical PEP 440
    version — parses as, a token-shaped string does not (the strict form
    refuses the non-canonical spellings too, like the ``v`` prefix)."""
    for good in ("0.1.0", "0.1.0.dev0", "0.1.0.dev1+g4c7fd77", "1.0rc1", "2.0.post3", "3!1.0"):
        hub._check_version(good, "the jepa_agent_version")
    for bad in ("0.1.0 (scratch)", "latest", "dev", "v0.1.0"):
        with pytest.raises(ValueError, match="PEP 440"):
            hub._check_version(bad, "the jepa_agent_version")


def test_push_model_publishes_only_the_allowlisted_config_fields(tmp_path, fake_api):
    """The uploaded config.json is rebuilt from validated fields — everything
    else the export recorded (or an editor added) is dropped, so it cannot
    carry a local path or anything unexamined."""
    src = an_export(tmp_path / "export")
    config = json.loads((src / CONFIG_FILE).read_text())
    config["notes"] = {"path": "/scratch/netid/notes.txt"}
    config["checkpoint"]["wandb_run_id"] = "abc123"
    config["checkpoint"]["dataset"]["path"] = "/scratch/netid/datasets/point_maze"
    (src / CONFIG_FILE).write_text(json.dumps(config))
    hub.push_model(src, "m", "mit")
    published = json.loads(fake_api.uploaded[CONFIG_FILE].decode())
    assert published == {
        "format_version": 1,
        "jepa_agent_version": "0.1.0",
        "model": DINO_MODEL,
        "action_dim": 2,
        "proprio_dim": 2,
        "sha256": {WEIGHTS_FILE: hub.sha256_file(src / WEIGHTS_FILE)},
        "checkpoint": {
            "sha256": "0" * 64,
            "env": "point_maze",
            "epoch": 3,
            "frameskip": 2,
            "git_commit": "1" * 40,
            "dataset": {"repo": "org/jepa-agent-point-maze", "commit": "2" * 40},
        },
    }


def test_the_backstop_scan_refuses_any_path_looking_word():
    """The scan is the backstop over the bytes about to leave the machine:
    a word that looks like a path — absolute, home-relative, on a drive
    letter, deeper than the org/name shape — refuses the push wherever a
    validated field missed it, while a URL or an hf:// reference is not a
    filesystem path."""
    for bad in (
        "/mnt/private/alice/run",
        "/tmp/x",
        "~/datasets/point_maze",
        "C:\\Users\\alice\\run",
        "netid/datasets/point_maze",
    ):
        with pytest.raises(ValueError, match="names a local filesystem path"):
            hub._refuse_local_paths({CARD: f"Trained in {bad}."})
    hub._refuse_local_paths(
        {
            CARD: "at `org/name`; metric `final_eval/success_rate`; see "
            '`load_jepa_wm("hf://org/jepa-agent-m@main")` and https://github.com/org/repo'
        }
    )


def test_push_model_concurrent_pushes_of_one_export_stage_independently(
    tmp_path, fake_api, monkeypatch
):
    """Two pushes of one export running at once cannot hand each other's files
    to the Hub: each stages in its own directory, verifies its own copy and
    uploads it — not a shared staging directory the second push would replace
    under the first."""
    src = an_export(tmp_path / "export")
    both_in_flight = threading.Barrier(2)
    uploads: list[tuple[Path, dict[str, bytes]]] = []

    def upload_folder(self, *, folder_path, repo_id, repo_type, commit_message, **kw):
        both_in_flight.wait(timeout=30)  # both pushes mid-flight together
        uploads.append(
            (
                Path(folder_path),
                {
                    p.relative_to(folder_path).as_posix(): p.read_bytes()
                    for p in sorted(Path(folder_path).rglob("*"))
                    if p.is_file()
                },
            )
        )
        return SimpleNamespace(oid="abc123")

    monkeypatch.setattr(_FakeApi, "upload_folder", upload_folder)
    errors: list[Exception] = []

    def push() -> None:
        try:
            hub.push_model(src, "m", "mit")
        except Exception as err:  # recorded and asserted on below
            errors.append(err)

    threads = [threading.Thread(target=push) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(uploads) == 2
    assert len({stage for stage, _ in uploads}) == 2  # each push its own staging
    expected = (src / WEIGHTS_FILE).read_bytes()
    for _, files in uploads:  # each uploaded its own verified copy
        assert files[WEIGHTS_FILE] == expected
        assert set(files) == {WEIGHTS_FILE, CONFIG_FILE, CARD}
    assert sorted(p.name for p in src.parent.iterdir()) == [src.name]  # no staging leftovers


def test_push_model_refuses_a_digest_map_that_escapes_the_export(tmp_path, fake_api):
    """Each key of the sha256 map is a path inside the export, like a
    checksum entry: a crafted map cannot point the check outside it."""
    src = an_export(tmp_path / "export")
    (tmp_path / "secret").write_text("s")
    config = json.loads((src / CONFIG_FILE).read_text())
    for rel in ("../secret", "/etc/passwd", "a/../../secret"):
        config["sha256"][rel] = "0" * 64
        (src / CONFIG_FILE).write_text(json.dumps(config))
        with pytest.raises(ValueError, match="invalid path in the sha256 map"):
            hub.push_model(src, "m", "mit")
        del config["sha256"][rel]
    assert fake_api.calls == []


def test_push_model_binds_a_results_table_to_the_export(tmp_path, fake_api):
    """A results table is quoted as this model's numbers, so its checkpoint
    identity must name these weights — the safetensors uploaded, or the
    checkpoint they came from; another model's table is refused, and so is one
    that states no identity at all."""
    src = an_export(tmp_path / "export")
    config = json.loads((src / CONFIG_FILE).read_text())

    def a_table(sha256: str) -> dict:
        return {
            "checkpoint": {"sha256": sha256},
            "metrics": {"final_eval/success_rate": {"mean": 0.42, "n": 3}},
        }

    hub.push_model(src, "m", "mit", results=a_table(config["sha256"][WEIGHTS_FILE]))
    hub.push_model(src, "m", "mit", results=a_table(config["checkpoint"]["sha256"]))
    assert "## Results" in fake_api.uploaded[CARD].decode()
    with pytest.raises(ValueError, match="not this export"):
        hub.push_model(src, "m", "mit", results=a_table("e" * 64))
    with pytest.raises(ValueError, match="records no checkpoint identity"):
        hub.push_model(src, "m", "mit", results={"metrics": {}})  # a table from before
    assert [c[0] for c in fake_api.calls] == ["create", "upload", "create", "upload"]


def test_the_model_card_states_what_the_config_records(tmp_path):
    rid = "org/jepa-agent-pointmaze-dino_channel-base"
    config = json.loads((an_export(tmp_path / "e") / CONFIG_FILE).read_text())
    card = hub.model_card("pointmaze-dino_channel-base", "mit", rid, config)
    assert card.startswith("---\nlicense: mit\n")  # the license, in front matter
    assert "Environment: `point_maze`." in card
    assert "Encoder: `ProjectedDinoV2Encoder` (`ChannelProjector`, `dinov2_vits14`)." in card
    assert "Training data: `org/jepa-agent-point-maze` at commit `" + "2" * 40 in card
    assert "Checkpoint epoch: 3." in card
    assert "Frameskip: 2." in card
    assert "Trained at jepa-agent commit `" + "1" * 40 in card
    assert 'load_jepa_wm("hf://org/jepa-agent-pointmaze-dino_channel-base@<revision>")' in card
    assert "## Results" not in card  # never invented


def test_the_card_names_a_given_training_dataset_and_refuses_an_unpinned_one(tmp_path, fake_api):
    src = an_export(tmp_path / "e", dataset={"local": "point_maze"})
    ref = "hf://org/jepa-agent-point_maze@" + "3" * 40
    hub.push_model(src, "m", "mit", training_data=ref)
    card = fake_api.uploaded[CARD].decode()
    assert "Training data: `org/jepa-agent-point_maze` at commit `" + "3" * 40 in card
    assert "local dataset" not in card
    hub.push_model(src, "m", "mit", training_data="hf://org/bench@" + "3" * 40 + "/umaze")
    card = fake_api.uploaded[CARD].decode()
    assert "Training data: `umaze/` in `org/bench` at commit `" + "3" * 40 in card
    config = json.loads((src / CONFIG_FILE).read_text())
    bad_refs = (
        "hf://org/jepa-agent-point_maze",  # unpinned
        "hf://org/x@main",
        "hf://a/b/c@" + "3" * 40,  # deeper than a repo id
        "hf://org/x`\n## Injected@" + "3" * 40,
    )
    for bad in bad_refs:
        with pytest.raises(ValueError):
            hub.model_card("m", "mit", "org/jepa-agent-m", config, training_data=bad)
    # an export whose provenance names a Hub dataset already keeps it
    hub_config = json.loads((an_export(tmp_path / "h") / CONFIG_FILE).read_text())
    with pytest.raises(ValueError, match="already names the training data"):
        hub.model_card("m", "mit", "org/jepa-agent-m", hub_config, training_data=ref)


def test_the_dinov2_line_appears_only_for_dino_encoders(tmp_path):
    rid = "org/jepa-agent-m"
    dino = json.loads((an_export(tmp_path / "d") / CONFIG_FILE).read_text())
    assert "derives from DINOv2" in hub.model_card("m", "mit", rid, dino)
    resnet = json.loads((an_export(tmp_path / "r", model=RESNET_MODEL) / CONFIG_FILE).read_text())
    assert "derives from DINOv2" not in hub.model_card("m", "mit", rid, resnet)
    # an export whose config names no encoder says nothing either way
    assert "derives from DINOv2" not in hub.model_card("m", "mit", rid, {"model": {}})
    # a DINOv2 nested under ConcatEncoder and GridPool (model/encoder=dino_2view_pool2)
    # still derives from it, and the encoder line names the whole stack
    two_view = json.loads(
        (an_export(tmp_path / "v", model=TWO_VIEW_MODEL) / CONFIG_FILE).read_text()
    )
    card = hub.model_card("m", "mit", rid, two_view)
    assert "derives from DINOv2" in card
    assert "- Encoder: `ConcatEncoder` (`GridPool`, `DinoV2Encoder`, `dinov2_vits14`)." in card
    # one encoder per part: the parts' classes are listed, each once
    per_part = {
        "encoder": {
            "_target_": "jepa_agent.models.encoders.ConcatEncoder",
            "encoders": {
                "rgb": RESNET_MODEL["encoder"],
                "depth": RESNET_MODEL["encoder"],
            },
        },
        "predictor": {"num_hist": 2},
    }
    card = hub.model_card("m", "mit", rid, {"model": per_part})
    assert "derives from DINOv2" not in card
    assert "- Encoder: `ConcatEncoder` (`ResNet18Encoder`)." in card


def test_a_results_table_appears_only_when_one_is_given(tmp_path):
    config = json.loads((an_export(tmp_path / "e") / CONFIG_FILE).read_text())
    table = {
        "metrics": {
            "final_eval/success_rate": {"mean": 0.42, "sd": 0.01, "n": 3},
            "final_eval/mean_dist": {"mean": None, "sd": None, "n": 0},
        }
    }
    card = hub.model_card("m", "mit", "org/jepa-agent-m", config, table)
    assert "| `final_eval/success_rate` | 0.420 ± 0.010 (n=3) |" in card
    assert "| `final_eval/mean_dist` | — |" in card  # a metric no run recorded
    # every name is inline code, so a name Markdown would otherwise render —
    # ``__X__`` as bold — is quoted, not rendered
    table["metrics"]["final_eval/__X__"] = {"mean": 1.0, "n": 1}
    card = hub.model_card("m", "mit", "org/jepa-agent-m", config, table)
    assert "| `final_eval/__X__` | 1.000 (n=1) |" in card
    bad_tables: list[dict] = [
        {},
        {"metrics": {}},
        {"metrics": {"x": {}}},
        {"metrics": "x"},
        # a metric name outside the one namespace bench records, or a cell
        # that would inject into the card
        {"metrics": {"envs/point_maze": {"mean": 1}}},
        {"metrics": {"__INJECTED__": {"mean": 1}}},
        {"metrics": {"final_eval/ok-1": {"mean": 1}}},
        {"metrics": {"final_eval/ok\n## Injected": {"mean": 1}}},
        {"metrics": {"a|b": {"mean": 1}}},
        {"metrics": {"m": {"mean": 1, "n": "3 | injected"}}},
        {"metrics": {"m": {"mean": 1, "sd": "0.01 | injected"}}},
    ]
    for bad in bad_tables:
        with pytest.raises(ValueError, match="results"):
            hub.model_card("m", "mit", "org/jepa-agent-m", config, bad)


@pytest.fixture
def fake_model_hub(tmp_path, monkeypatch):
    """A remote model repo: snapshot_download resolves any revision to its
    snapshot, a complete export directory."""
    import huggingface_hub

    snap = tmp_path / "hub" / "models--org--jepa-agent-m" / "snapshots" / "c0ffee"
    an_export(snap)
    calls = []

    def snapshot_download(repo_id, *, repo_type, revision):
        calls.append((repo_id, repo_type, revision))
        assert repo_type == "model"
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return SimpleNamespace(snap=snap, calls=calls)


def test_fetch_model_returns_the_verified_snapshot_dir(fake_model_hub):
    assert hub.fetch_model("m") == fake_model_hub.snap
    assert fake_model_hub.calls == [("jepa-agent/m", "model", None)]


def test_fetch_model_takes_a_revision_or_a_full_path(fake_model_hub):
    hub.fetch_model("m@v1")
    hub.fetch_model("hf://me/my-model", revision="dev")
    assert fake_model_hub.calls == [
        ("jepa-agent/m", "model", "v1"),
        ("me/my-model", "model", "dev"),
    ]
    with pytest.raises(ValueError, match="pins revision"):
        hub.fetch_model("m@v1", revision="v2")


def test_cli_model_fetch_downloads_and_verifies_only_the_named_folder(
    tmp_path, monkeypatch, capsys
):
    import huggingface_hub

    snap = tmp_path / "snapshots" / "46af7f6"
    folder = "umaze/sg/ja-v0"
    export = an_export(snap / folder)
    calls = []

    def snapshot_download(repo_id, *, repo_type, revision, allow_patterns=None):
        calls.append((repo_id, repo_type, revision, allow_patterns))
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    path = f"hf://jepa-agent/model-zoo@46af7f6/{folder}"
    assert hub.main(["model", "fetch", path]) == 0
    assert calls == [("jepa-agent/model-zoo", "model", "46af7f6", [f"{folder}/*"])]
    assert capsys.readouterr().out.strip() == str(export)

    (export / WEIGHTS_FILE).write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match=rf"altered: {WEIGHTS_FILE}"):
        hub.fetch_model(path)


def test_fetch_model_refuses_a_snapshot_that_fails_verification(fake_model_hub):
    (fake_model_hub.snap / WEIGHTS_FILE).write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match=rf"altered: {WEIGHTS_FILE}"):
        hub.fetch_model("m")


def test_fetch_model_refuses_a_name_push_would_refuse(fake_model_hub):
    for bad in ("../escaped", "a/b", "", "a\\b", "a\nb"):
        with pytest.raises(ValueError, match="Hub repo name"):
            hub.fetch_model(bad)
    assert fake_model_hub.calls == []


# -- CLI --------------------------------------------------------------------------


def test_cli_fetch_defaults_to_data_like_the_configs(tmp_path, fake_hub, monkeypatch):
    monkeypatch.delenv("DATASET_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert hub.main(["fetch", "pushobj"]) == 0
    assert (tmp_path / "data" / "pushobj" / CHECKSUMS).is_file()


def test_cli_fetch_uses_dataset_dir(tmp_path, fake_hub, monkeypatch):
    monkeypatch.setenv("DATASET_DIR", str(tmp_path / "d"))
    assert hub.main(["fetch", "pushobj"]) == 0
    assert (tmp_path / "d" / "pushobj" / CHECKSUMS).is_file()


def test_cli_verify_and_checksum(tmp_path, capsys):
    (tmp_path / "f").write_bytes(b"x")
    assert hub.main(["checksum", str(tmp_path)]) == 0
    assert hub.main(["verify", str(tmp_path)]) == 0
    (tmp_path / "f").write_bytes(b"y")
    assert hub.main(["verify", str(tmp_path)]) == 1
    assert "altered: f" in capsys.readouterr().out


def test_cli_model_fetch_prints_the_snapshot_dir(fake_model_hub, capsys):
    assert hub.main(["model", "fetch", "m@v1"]) == 0
    assert capsys.readouterr().out.strip() == str(fake_model_hub.snap)


def test_cli_model_push_uploads_with_a_results_table(tmp_path, fake_api, capsys):
    src = an_export(tmp_path / "export")
    config = json.loads((src / CONFIG_FILE).read_text())
    results = tmp_path / "table.json"
    results.write_text(
        json.dumps(
            {
                "checkpoint": {"sha256": config["sha256"][WEIGHTS_FILE]},
                "metrics": {"final_eval/success_rate": {"mean": 0.42, "n": 3}},
            }
        )
    )
    assert (
        hub.main(
            [
                "model",
                "push",
                str(src),
                "--name",
                "m",
                "--license",
                "mit",
                "--results",
                str(results),
            ]
        )
        == 0
    )
    assert fake_api.calls[0] == ("create", "jepa-agent/m", "model", True)
    assert "| `final_eval/success_rate` | 0.420 (n=3) |" in fake_api.uploaded[CARD].decode()


def test_cli_model_push_requires_a_name_and_a_license(tmp_path):
    src = an_export(tmp_path / "export")
    for argv in (["model", "push", str(src)], ["model", "push", str(src), "--name", "m"]):
        with pytest.raises(SystemExit):
            hub.main(argv)
    with pytest.raises(SystemExit):
        hub.main(["model"])  # a subcommand is required too


@pytest.mark.parametrize(
    ("path", "repo", "revision", "folder"),
    [
        ("hf://org/name", "org/name", None, None),
        ("hf://org/name@abc", "org/name", "abc", None),
        ("hf://org/name@46af7f6/umaze/sg", "org/name", "46af7f6", "umaze/sg"),
        ("hf://org/name/umaze", "org/name", None, "umaze"),
    ],
)
def test_split_model_path_reads_an_optional_folder(path, repo, revision, folder):
    ref, got = hub.split_model_path(path)
    assert (ref.repo_id, ref.revision, got) == (repo, revision, folder)


@pytest.mark.parametrize("path", ["hf://org/name@46af7f6/", "hf://org/name@46af7f6/../x"])
def test_split_model_path_refuses_a_folder_outside_the_repo(path):
    with pytest.raises(ValueError):
        hub.split_model_path(path)
