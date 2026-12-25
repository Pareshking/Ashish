"""A change to the ranking's code discards last night's published table (25 Dec 2026:
the filters changed, the version did not, and the site served the old counts)."""
import shutil

from src.engine import pipeline


def test_changing_the_ranking_code_changes_the_version(tmp_path, monkeypatch):
    from pathlib import Path

    for name in pipeline._RANKING_CODE:
        shutil.copy(Path(pipeline.__file__).parent / name, tmp_path / name)
    monkeypatch.setattr(pipeline, "__file__", str(tmp_path / "pipeline.py"))
    assert pipeline.pipeline_version() == pipeline.PIPELINE_VERSION
    for name in pipeline._RANKING_CODE:
        before = pipeline.pipeline_version()
        (tmp_path / name).write_text((tmp_path / name).read_text() + "\n# changed\n")
        assert pipeline.pipeline_version() != before, name
