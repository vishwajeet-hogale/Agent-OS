"""Resume index on a real Postgres test database with a fake embedder."""

import pytest
from sqlalchemy import text

from app.tools import vectors
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import FakeEmbedder, make_settings

RESUMES = {
    "Perception": "Computer vision engineer. Object detection, semantic segmentation, tracking, "
    "lidar camera fusion, PyTorch, CUDA, autonomous driving perception stack.",
    "Infra": "ML infrastructure engineer. Kubernetes, distributed training, model serving, "
    "SGLang, GPU clusters, CI/CD, observability, Terraform.",
    "Eval": "LLM evaluation engineer. Agent benchmarks, prompt scoring, LLM-as-judge, "
    "evaluation harnesses, datasets, regression tracking.",
}


@pytest.fixture
def resume_dir(tmp_path, monkeypatch, pg_engine):
    for name, body in RESUMES.items():
        (tmp_path / f"{name}.pdf").write_text(body)
    monkeypatch.setattr(vectors, "extract_text", lambda p: p.read_text())
    s = make_settings()
    s.paths.resumes = tmp_path
    set_tool_deps(ToolDeps(s, pg_engine, FakeEmbedder()))
    return tmp_path


async def test_index_search_and_incremental_reindex(resume_dir, pg_engine):
    first = await vectors.index_resumes()
    assert sorted(first["added"]) == sorted(RESUMES)
    assert first["ivf_lists"] == 1
    async with pg_engine.connect() as conn:
        idx = (
            await conn.execute(
                text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"),
                {"n": vectors.INDEX_NAME},
            )
        ).scalar_one()
    assert "ivfflat" in idx

    again = await vectors.index_resumes()
    assert again["unchanged"] == 3 and not again["added"] and not again["updated"]

    (resume_dir / "Eval.pdf").write_text(RESUMES["Eval"] + " Langfuse tracing.")
    (resume_dir / "Infra.pdf").unlink()
    third = await vectors.index_resumes()
    assert third["updated"] == ["Eval"] and third["removed"] == ["Infra"]

    hits = await vectors.search_resumes("object detection and segmentation for autonomous driving")
    assert hits[0]["variant"] == "Perception"
    assert hits[0]["chunks"]


def test_chunking_keeps_overlap_and_limits():
    text_ = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = vectors.chunk_text(text_, size=500, overlap=100)
    assert len(chunks) > 3
    assert all(len(c) <= 700 for c in chunks)
