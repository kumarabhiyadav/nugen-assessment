from pathlib import Path

from itax.pipeline.state import AlignmentRecord, PipelineState


def test_concurrent_writers_do_not_clobber_each_other(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.json"
    PipelineState(alignments={"a": AlignmentRecord(alignment_id="al_a", base_model_id="m")}).save(
        path
    )

    slow = PipelineState.load(path)  # long-running process loads early...
    fast = PipelineState.load(path)
    fast.alignments["a"].model_id = "model_a"  # ...another process deploys "a"
    fast.save(path)

    slow.alignments["b"] = AlignmentRecord(alignment_id="al_b", base_model_id="m")
    slow.save(path)  # ...then the slow one saves its own change

    final = PipelineState.load(path)
    assert final.alignments["a"].model_id == "model_a"
    assert final.alignments["b"].alignment_id == "al_b"
    assert slow.alignments["a"].model_id == "model_a"  # in-memory view refreshed too


def test_archived_failure_is_not_resurrected(tmp_path: Path) -> None:
    path = tmp_path / "pipeline.json"
    dead = AlignmentRecord(alignment_id="al_dead", base_model_id="m", status="FAILED")
    PipelineState(alignments={"core": dead}).save(path)

    st = PipelineState.load(path)
    st.failed_alignments.append(st.alignments.pop("core"))
    st.alignments["core"] = AlignmentRecord(alignment_id="al_new", base_model_id="m")
    st.save(path)

    final = PipelineState.load(path)
    assert final.alignments["core"].alignment_id == "al_new"
    assert [r.alignment_id for r in final.failed_alignments] == ["al_dead"]
