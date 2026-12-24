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
    s.outreach.resume.folders = []  # never my real folders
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


async def test_keyword_and_hybrid_search_across_folders(resume_dir, pg_engine, tmp_path_factory):
    from app.tools.deps import deps

    extra = tmp_path_factory.mktemp("downloaded")
    (extra / "Me_Apple_VisionVLM.pdf").write_text(
        "Vision language models, multimodal retrieval, VLM fine-tuning, Swift."
    )
    (extra / "Me_Apple_VisionVLM (1).pdf").write_text("browser copy")
    deps().settings.outreach.resume.folders = [resume_dir, extra]
    out = await vectors.index_resumes()
    assert "Me_Apple_VisionVLM" in out["added"] and len(out["folders"]) == 2
    assert not any("(1)" in v for v in out["added"])  # browser copies skipped

    # keyword side alone finds exact terms a fake embedding can't
    kw = await vectors.search_resumes("terraform kubernetes", mode="keyword")
    assert kw[0]["variant"] == "Infra" and kw[0]["keyword"] > 0
    hy = await vectors.search_resumes("multimodal VLM fine-tuning")
    assert hy[0]["variant"] == "Me_Apple_VisionVLM" and hy[0]["fused"] > 0

    # indexing one folder on its own does not drop the other folder's resumes
    alone = await vectors.index_resumes(str(resume_dir))
    assert alone["removed"] == []


def test_chunking_keeps_overlap_and_limits():
    text_ = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = vectors.chunk_text(text_, size=500, overlap=100)
    assert len(chunks) > 3
    assert all(len(c) <= 700 for c in chunks)


async def test_rebuild_embeds_every_pdf_again(resume_dir, pg_engine):
    await vectors.index_resumes()
    out = await vectors.index_resumes(rebuild=True)
    assert out["cleared"] == 3
    assert sorted(out["added"]) == sorted(RESUMES) and out["unchanged"] == 0
    hits = await vectors.search_resumes("object detection and segmentation for autonomous driving")
    assert hits[0]["variant"] == "Perception"


async def test_closest_focus_ranks_my_role_resumes(resume_dir, pg_engine):
    from app.tools.deps import deps

    deps().settings.outreach.resume.focus = {"Perception": ["camera", "lidar"], "Infra": ["mlops"]}
    ranked = await vectors.closest_focus("camera and lidar perception")
    assert {r["variant"] for r in ranked} == {"Perception", "Infra"}
    assert ranked[0]["score"] >= ranked[1]["score"]
    assert await vectors.closest_focus("   ") == []


async def test_full_index_drops_folders_no_longer_configured(
    resume_dir, pg_engine, tmp_path_factory
):
    from app.tools.deps import deps

    extra = tmp_path_factory.mktemp("downloaded")
    (extra / "Me_New.pdf").write_text("Latest projects: multi-agent systems, MCP, LangGraph.")
    deps().settings.outreach.resume.folders = [resume_dir, extra]
    await vectors.index_resumes()
    deps().settings.outreach.resume.folders = [extra]  # only my latest folder now
    deps().settings.paths.resumes = None
    out = await vectors.index_resumes()
    assert sorted(out["removed"]) == sorted(RESUMES)
    hits = await vectors.search_resumes("multi-agent systems", mode="keyword")
    assert [h["variant"] for h in hits] == ["Me_New"]
