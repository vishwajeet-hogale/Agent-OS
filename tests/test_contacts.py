"""Contacts: CSV import from the cold mail repo, search filters, the contact finder agent."""

import csv
import json

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import text

from app.agents.contact_finder.graph import summarize
from app.importers.coldmail import import_csv
from app.registry import tools as tool_registry
from app.registry.agents import AgentRegistry
from app.runtime import run_graph
from app.streaming.sinks import CollectingSink
from app.tools.db_tools import contact_companies, search_contacts, status_filter
from app.tools.deps import ToolDeps, set_tool_deps
from tests.conftest import make_settings, stream_reply

HEADER = [
    "First Name", "Last Name", "Title", "Company", "Company Name for Emails", "Email",
    "Seniority", "Industry", "Mobile Phone", "Person Linkedin Url", "City", "State", "Country",
    "Keywords", "Stage", "Reached Out", "Followed Up", "Replied to mail", "Status", "Timestamp",
]  # fmt: skip


def write_csv(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADER})


ROWS = [
    {
        "First Name": "Ada", "Last Name": "Lovelace", "Title": "Technical Recruiter",
        "Company": "Stripe, Inc.", "Email": "ADA@stripe.com", "Seniority": "senior",
        "Industry": "financial services", "Mobile Phone": "+1 617 555 0100",
        "Person Linkedin Url": "http://www.linkedin.com/in/ada", "City": "Boston",
        "State": "Massachusetts", "Country": "United States", "Stage": "Cold",
        "Reached Out": "No", "Followed Up": "No", "Replied to mail": "No",
        "Status": "Followed Up", "Timestamp": "2026-11-01 10:00:00",
    },
    {
        "First Name": "Bo", "Last Name": "Chen", "Title": "ML Engineer", "Company": "Stripe",
        "Email": "bo@stripe.com", "City": "San Francisco", "State": "California",
        "Reached Out": "Yes", "Followed Up": "No", "Replied to mail": "No",
        "Timestamp": "2026-12-01 10:00:00",
    },
    {
        "First Name": "Cy", "Last Name": "Diaz", "Title": "Talent Acquisition Partner",
        "Company": "Waymo", "Email": "cy@waymo.com", "Industry": "robotics",
        "Reached Out": "Yes", "Followed Up": "Yes", "Replied to mail": "Yes",
    },
    {"First Name": "", "Last Name": "", "Email": "nobody@x.com"},
]  # fmt: skip


async def seed(pg_engine, tmp_path):
    f = tmp_path / "contacts.csv"
    write_csv(f, ROWS)
    before = f.read_bytes()
    rep = await import_csv(pg_engine, f, follow_up_days=[5, 10])
    assert f.read_bytes() == before  # the cold mail repo's file is only read
    set_tool_deps(ToolDeps(make_settings(), pg_engine, None))
    return rep


async def test_csv_import_maps_app_columns_not_apollo_status(pg_engine, tmp_path):
    rep = await seed(pg_engine, tmp_path)
    assert (rep.read, rep.created, rep.skipped) == (4, 3, 1)
    assert rep.statuses == {"new": 1, "sent": 1, "replied": 1}
    async with pg_engine.connect() as c:
        ada = (
            await c.execute(
                text(
                    "SELECT c.email, c.linkedin_url, c.parsed_json, o.status, o.notes "
                    "FROM contacts c JOIN outreach o ON o.contact_id = c.id WHERE c.name = 'Ada Lovelace'"
                )
            )
        ).one()
    assert ada.email == "ada@stripe.com" and ada.linkedin_url == "https://www.linkedin.com/in/ada"
    assert ada.status == "new"  # Apollo's "Followed Up" is not the app's tracking
    assert "Apollo status: Followed Up" in ada.notes
    assert ada.parsed_json["apollo"]["city"] == "Boston"
    assert "555" not in json.dumps(ada.parsed_json)  # phone numbers are not imported
    again = await import_csv(pg_engine, tmp_path / "contacts.csv", follow_up_days=[5, 10])
    assert again.created == 0 and again.updated == 3


def test_status_phrases():
    assert status_filter("people I haven't emailed") == ["new"]
    assert status_filter("not contacted") == ["new"]
    assert status_filter("replied") == ["replied"]
    assert status_filter("awaiting reply") == ["sent", "follow_up_1", "follow_up_2"]
    assert status_filter("follow_up_1") == ["follow_up_1"]
    assert status_filter(None) is None and status_filter("whatever") is None


async def test_search_filters(pg_engine, tmp_path):
    await seed(pg_engine, tmp_path)
    names = lambda r: sorted(c["name"] for c in r["contacts"])  # noqa: E731
    assert names(await search_contacts(company="stripe inc")) == ["Ada Lovelace", "Bo Chen"]
    assert names(await search_contacts(title="recruiters")) == ["Ada Lovelace", "Cy Diaz"]
    r = await search_contacts(company="Stripe", status="not contacted")
    assert names(r) == ["Ada Lovelace"] and r["total"] == 1
    assert names(await search_contacts(location="california")) == ["Bo Chen"]
    assert names(await search_contacts(industry="robot")) == ["Cy Diaz"]
    assert names(await search_contacts(query="financial")) == ["Ada Lovelace"]
    assert (await search_contacts(company="'; drop table contacts; --"))["total"] == 0
    comps = await contact_companies()
    assert comps[0]["company"].startswith("Stripe") or comps[0]["contacts"] >= 1
    assert sum(c["contacts"] for c in comps) == 3


async def test_contact_finder_from_chat(fake_llm, gateway_factory, pg_engine, tmp_path):
    from app.orchestrator.graph import build_orchestrator

    await seed(pg_engine, tmp_path)

    def llm(body):
        system = body["messages"][0]["content"]
        if system.startswith("You route"):
            return stream_reply(
                json.dumps({"intents": [{"intent": "find_contacts", "confidence": 0.9}]})
            )
        return stream_reply(json.dumps({"company": "Stripe", "status": "not contacted"}))

    fake_llm.handler = llm
    gw = gateway_factory()
    tool_registry.load_local_tools()
    set_tool_deps(ToolDeps(gw.settings, pg_engine, None))
    reg = AgentRegistry.discover(known_tools=set(tool_registry.REGISTRY))
    graph = build_orchestrator(gw.settings, gw, reg, checkpointer=InMemorySaver())
    out = await run_graph(
        graph,
        {"messages": [HumanMessage(content="who at Stripe haven't I emailed yet?")]},
        settings=gw.settings,
        sink=CollectingSink(),
        thread_id="f",
        root_agent="orchestrator",
        intent="chat",
    )
    assert out.status == "ok", out.error
    assert "1 contact(s) match" in out.final and "Ada Lovelace" in out.final
    assert "Bo Chen" not in out.final


def test_summarize_companies_and_empty():
    out = summarize(
        {"companies": [{"company": "Apple", "contacts": 3, "statuses": {"new": 2, "replied": 1}}]}
    )
    assert "| Apple | 3 | not contacted 2, replied 1 |" in out
    assert summarize({"filters": {"company": "X"}, "total": 0}) == "No contacts match (company: X)."


async def test_sector_av_matches_company_groups(pg_engine, tmp_path):
    await seed(pg_engine, tmp_path)
    sectors = {
        "autonomous_vehicles": {"aliases": ["av", "self-driving"], "companies": ["Waymo", "=Oxa"]}
    }
    set_tool_deps(ToolDeps(make_settings(sectors=sectors), pg_engine, None))
    names = lambda r: sorted(c["name"] for c in r["contacts"])  # noqa: E731
    r = await search_contacts(industry="AV")  # how slot filling usually passes it
    assert names(r) == ["Cy Diaz"] and r["sector"] == "autonomous_vehicles"
    assert names(await search_contacts(company="self-driving companies")) == ["Cy Diaz"]
    assert names(await search_contacts(sector="av", title="talent")) == ["Cy Diaz"]
    assert (await search_contacts(industry="robot"))["sector"] is None  # plain industry filter
    comps = await contact_companies(sector="AV")
    assert [c["company"] for c in comps] == ["Waymo"]
    import pytest

    with pytest.raises(ValueError, match="unknown sector"):
        await search_contacts(sector="fintech")


async def test_company_match_ignores_spacing_and_dots(pg_engine):
    from app.tools.db_tools import upsert_contact

    set_tool_deps(ToolDeps(make_settings(), pg_engine, None))
    await upsert_contact({"name": "An Li", "email": "an@helm.ai", "company": "Helm.ai"})
    await upsert_contact({"name": "Bo Ma", "email": "bo@helm.ai", "company": "Helm AI"})
    await upsert_contact({"name": "Cy Ng", "email": "cy@x.com", "company": "Helmsman"})
    for q in ("Helm.ai", "helm ai", "HelmAI"):
        r = await search_contacts(company=q)
        assert sorted(c["name"] for c in r["contacts"]) == ["An Li", "Bo Ma"], q
