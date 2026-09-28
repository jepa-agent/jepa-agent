"""jepa_agent.hub: Hub references, local passthrough, checksums, and the CLI over a fake Hub."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from jepa_agent import hub
from jepa_agent.hub import (
    CHECKSUMS,
    HubRef,
    resolve_data_path,
    verify_checksums,
    write_checksums,
)


def test_hub_ref_parses_org_name_and_optional_revision():
    assert HubRef.parse("hf://org/name") == HubRef("org/name", None)
    assert HubRef.parse("hf://org/name@v1") == HubRef("org/name", "v1")
    assert str(HubRef("org/name", "v1")) == "hf://org/name@v1"
    for bad in ("hf://name", "hf:///name", "hf://org/", "hf://a/b/c", "org/name"):
        with pytest.raises(ValueError):
            HubRef.parse(bad)


def test_local_paths_pass_through_untouched(tmp_path):
    assert resolve_data_path(tmp_path / "pusht") == tmp_path / "pusht"
    assert resolve_data_path("data/pusht") == Path("data/pusht")


def test_hub_path_resolves_through_snapshot_download(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot_download(repo_id, repo_type, revision):
        calls.append((repo_id, repo_type, revision))
        return str(tmp_path / "snap")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert resolve_data_path("hf://org/coll@v2") == tmp_path / "snap"
    assert calls == [("org/coll", "dataset", "v2")]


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

    (tmp_path / "states" / "a.bin").write_bytes(b"\x01" * 3000)
    assert verify_checksums(tmp_path) == ["altered: states/a.bin"]
    (tmp_path / "states" / "a.bin").unlink()
    assert verify_checksums(tmp_path) == ["missing: states/a.bin"]


def test_checksums_refuse_an_empty_directory_and_malformed_lines(tmp_path):
    with pytest.raises(ValueError):
        write_checksums(tmp_path)
    (tmp_path / CHECKSUMS).write_text("nonsense\n")
    with pytest.raises(ValueError):
        hub.read_checksums(tmp_path)


def _publish(src: Path) -> None:
    (src / "manifest.json").write_text('{"schema_version": 2, "env_name": "pusht"}')
    (src / "obses.bin").write_bytes(b"frames")
    write_checksums(src)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """snapshot_download copies a prepared repo into local_dir; records its calls."""
    import shutil

    import huggingface_hub

    repo = tmp_path / "remote"
    repo.mkdir()
    _publish(repo)
    calls = []

    def snapshot_download(repo_id, repo_type, revision, local_dir):
        calls.append((repo_id, repo_type, revision, Path(local_dir)))
        shutil.copytree(repo, local_dir, dirs_exist_ok=True)
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return SimpleNamespace(repo=repo, calls=calls)


def test_repo_naming():
    assert hub.repo_id("pushobj") == "agentic-learning-ai-lab/jepa-agent-pushobj"


def test_fetch_downloads_into_dest_name_and_verifies(tmp_path, fake_hub):
    dest = tmp_path / "datasets"
    got = hub.fetch("pushobj", dest, revision="v1")
    assert got == dest / "pushobj"
    assert fake_hub.calls == [("agentic-learning-ai-lab/jepa-agent-pushobj", "dataset", "v1", got)]
    assert verify_checksums(got) == []


def test_fetch_fails_loudly_on_a_corrupt_download(tmp_path, fake_hub):
    (fake_hub.repo / "obses.bin").write_bytes(
        b"not the frames"
    )  # the checksum file still lists the original
    with pytest.raises(RuntimeError, match=r"altered: obses\.bin"):
        hub.fetch("pushobj", tmp_path / "datasets")


def test_fetch_without_checksums_only_warns(tmp_path, fake_hub, caplog):
    (fake_hub.repo / CHECKSUMS).unlink()
    with caplog.at_level("WARNING"):
        hub.fetch("pushobj", tmp_path / "datasets")
    assert any("nothing to verify" in r.message for r in caplog.records)


def test_push_writes_checksums_and_card_then_uploads(tmp_path, monkeypatch):
    src = tmp_path / "pushobj"
    src.mkdir()
    (src / "manifest.json").write_text('{"schema_version": 2, "env_name": "pushobj"}')
    (src / "obses.bin").write_bytes(b"frames")
    uploads = []

    class FakeApi:
        def create_repo(self, repo_id, repo_type, private, exist_ok):
            uploads.append(("create", repo_id, repo_type, private, exist_ok))

        def upload_folder(self, folder_path, repo_id, repo_type, commit_message):
            uploads.append(("upload", Path(folder_path), repo_id, repo_type, commit_message))
            return SimpleNamespace(oid="abc123")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert hub.push(src, "pushobj", "cc-by-4.0") == "abc123"
    assert verify_checksums(src) == []
    card = (src / "README.md").read_text()
    assert card.startswith("---\nlicense: cc-by-4.0\n")
    assert (
        "Environment: `pushobj`." in card
        and "hf://agentic-learning-ai-lab/jepa-agent-pushobj@" in card
    )
    assert uploads == [
        ("create", "agentic-learning-ai-lab/jepa-agent-pushobj", "dataset", True, True),
        ("upload", src, "agentic-learning-ai-lab/jepa-agent-pushobj", "dataset", "pushobj: upload"),
    ]


def test_push_keeps_an_existing_card(tmp_path, monkeypatch):
    src = tmp_path / "coll"
    src.mkdir()
    (src / "obses.bin").write_bytes(b"frames")
    (src / "README.md").write_text("---\nlicense: mit\n---\nhand-written\n")
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda: SimpleNamespace(
            create_repo=lambda *a, **kw: None,
            upload_folder=lambda *a, **kw: SimpleNamespace(oid="o"),
        ),
    )
    hub.push(src, "coll", "cc-by-4.0", repo="me/coll", private=False)
    assert (src / "README.md").read_text().endswith("hand-written\n")


def test_cli_fetch_needs_a_destination(monkeypatch):
    monkeypatch.delenv("DATASET_DIR", raising=False)
    with pytest.raises(SystemExit):
        hub.main(["fetch", "pushobj"])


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
