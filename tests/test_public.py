import json

import httpx
import pytest
from fastapi.testclient import TestClient

from bugloc import embed, llm
from bugloc.data import RECENT
from bugloc.demo import app as demo, public
from bugloc.demo.index import EXAMPLES, REPOS, DemoIndex
from test_demo import FakeLLM, client, events  # noqa: F401  (client is a fixture)
from test_rewrite import SCHEMA, make, reply


def test_visitor_limit_covers_an_hour_and_each_visitor_separately():
    now = [0.0]
    limit = public.HourlyLimit(2, clock=lambda: now[0])
    limit.use("a"), limit.use("a"), limit.use("b")
    with pytest.raises(public.VisitorLimit):
        limit.use("a")
    now[0] = 3601
    limit.use("a")
    assert set(limit.used) == {"a"}  # idle visitors are forgotten


def test_visitors_are_told_apart_by_the_proxy_header():
    assert public.visitor({"fly-client-ip": "1.2.3.4"}, "10.0.0.1") == "1.2.3.4"
    assert public.visitor({}, "10.0.0.1") == "10.0.0.1"
    assert public.visitor({"fly-client-ip": "2001:db8::1"}, "x") == public.visitor({"fly-client-ip": "2001:db8::ffff"}, "x")


@pytest.mark.parametrize("limits,day,blocked", [
    ({"day": 0.01, "month": 1}, "date('now')", True), ({"day": 0.01, "month": 1}, "date('now', '-1 day')", False),
    ({"day": 1, "month": 0.01}, "date('now', 'start of month')", True), ({"day": 1, "month": 0.01}, "date('now', 'start of month', '-1 day')", False)])
def test_daily_and_monthly_caps_count_only_their_own_period(tmp_path, limits, day, blocked):
    client = make(tmp_path, lambda r: reply({"n": 1}))
    client.limits = limits
    client.db.execute(f"INSERT INTO spend (dollars, day) VALUES (0.0099, {day})")
    if blocked:
        with pytest.raises(llm.SpendingCap):
            client.ask("i", "t", "n", SCHEMA)
    else:
        assert client.ask("i", "t", "n", SCHEMA) == {"n": 1}


def test_older_spending_records_still_count_towards_the_project_total(tmp_path):
    import sqlite3
    with sqlite3.connect(tmp_path / "old.sqlite") as db:
        db.execute("CREATE TABLE spend (dollars REAL)")
        db.execute("INSERT INTO spend VALUES (1.5)")
    client = llm.LLM(tmp_path / "old.sqlite")
    assert client.spent() == 1.5 and client.spent("day") == 0


def test_stored_answers_skip_the_visitor_limit(tmp_path):
    def refuse():
        raise public.VisitorLimit
    client = make(tmp_path, lambda r: reply({"n": 1}))
    client.ask("i", "t", "n", SCHEMA)
    client.before_send = refuse
    assert client.ask("i", "t", "n", SCHEMA) == {"n": 1}
    with pytest.raises(public.VisitorLimit):
        client.ask("i", "new", "n", SCHEMA)


def test_public_site_limits_and_messages(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(public, "PUBLIC", True)
    monkeypatch.setattr(demo, "new_searches", public.HourlyLimit(1))

    def counted(text, before_send=None):
        before_send()
        return [1.0, 0.0]
    monkeypatch.setattr(demo, "embed_query", counted)
    search = {"repo": "o/r", "text": "parse_date"}
    headers = {"fly-client-ip": "1.1.1.1"}
    assert client.post("/api/search", json=search, headers=headers).json()["dense"]
    limited = client.post("/api/search", json=search, headers=headers).json()
    assert limited["dense"] is None and limited["bm25"] and "past hour" in limited["warning"]
    assert client.post("/api/search", json=search, headers={"fly-client-ip": "2.2.2.2"}).json()["dense"]

    monkeypatch.setattr(demo, "new_investigations", public.HourlyLimit(5))
    for error, words in ((llm.SpendingCap("$0.10"), "spending limit"), (SystemExit("OPENAI_API_KEY"), "didn't answer")):
        monkeypatch.setattr(demo, "LLM", lambda **options: FakeLLM(error=error))
        text = client.post("/api/investigate", json=search, headers=headers).text
        assert words in text and "$0.10" not in text and "KEY" not in text


def test_an_investigation_counts_once_however_many_requests_it_makes():
    limit = public.HourlyLimit(1)
    use = public.once(lambda: limit.use("a"))
    use(), use(), use()
    with pytest.raises(public.VisitorLimit):
        public.once(lambda: limit.use("a"))()


def test_huge_requests_are_refused(client):  # noqa: F811
    assert client.post("/api/search", content=b"x" * 200_001).status_code == 413
    assert client.post("/api/search", content=iter([b"{}"])).status_code == 413  # no stated size


@pytest.mark.skipif(not public.SEED.exists(), reason="needs `bugloc demo-seed`")
def test_every_example_is_free_on_a_fresh_server(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "STATE", tmp_path)
    monkeypatch.setattr(embed, "STATE", tmp_path)
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: pytest.fail("something was sent"))
    public.load_seed()
    recent = {r["instance_id"]: r for r in json.loads(RECENT.read_text())}
    indexes = {repo: DemoIndex.load(repo) for repo in REPOS}
    for name in EXAMPLES:
        *_, last = indexes[recent[name]["repo"]].investigate(llm.LLM(limits={"day": 0}), public.example_text(recent[name]), embed.embed_query)
        assert last["result"]["picks"]


def test_waiting_visitors_are_told_and_not_kept_forever(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(demo, "MAX_WAIT", 0.05)
    monkeypatch.setattr(demo, "LLM", lambda **options: FakeLLM(error=AssertionError("nothing should be sent")))
    with demo.investigating:
        text = client.post("/api/investigate", json={"repo": "o/r", "text": "parse_date"}).text
    first, last = [json.loads(line) for line in text.splitlines()]
    assert first["step"] == "wait" and "still running" in last["error"]
    assert not demo.investigating.locked()
