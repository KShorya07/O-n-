import json
import sqlite3

import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException

from app import workflows


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("BRIEFREADY_DB_PATH", str(tmp_path / "briefready-test.db"))
    workflows.init_db()
    yield


def _project():
    import uuid
    user_id = str(uuid.uuid4())
    with workflows._database() as db:
        db.execute("INSERT INTO users VALUES (?,?,?,?)", (user_id, "tester-" + user_id + "@example.com", "test-hash", workflows._now()))
    user = {"id": user_id, "email": "tester@example.com"}
    project = workflows.create_project(workflows.ProjectCreate(
        name="Test project",
        original_request="Build a small project dashboard for the team.",
        analysis={"confirmed_requirements": []},
        brief={"overview": "Initial scope", "deliverables": []},
    ), user=user)
    return project, user


def _pending_proposal(project_id, proposed_brief):
    reply_id = "reply-test"
    proposal_id = "proposal-test"
    with workflows._database() as db:
        db.execute(
            "INSERT INTO client_replies VALUES (?,?,?,?,?)",
            (reply_id, project_id, "Please update the overview.", json.dumps({}), workflows._now()),
        )
        db.execute(
            "INSERT INTO change_proposals VALUES (?,?,?,?,?,'pending',NULL,?,NULL)",
            (proposal_id, project_id, reply_id, json.dumps([]),
             json.dumps(proposed_brief), workflows._now()),
        )
    return proposal_id


def test_create_project_persists_initial_version(isolated_db):
    project, user = _project()
    assert workflows.get_project(project["id"], user=user)["brief"]["overview"] == "Initial scope"
    versions = workflows.list_versions(project["id"], user=user)
    assert len(versions) == 1
    assert versions[0]["version_number"] == 1


def test_manual_edit_creates_new_version(isolated_db):
    project, user = _project()
    result = workflows.update_brief(project["id"], {"overview": "Edited"}, note="Reviewed", user=user)
    assert result["version"] == 2
    assert workflows.get_project(project["id"], user=user)["brief"]["overview"] == "Edited"


def test_accept_proposal_updates_brief_and_adds_version(isolated_db):
    project = _project()
    proposal = _pending_proposal(project["id"], {"overview": "Client-approved scope"})
    result = workflows.decide_proposal(
        project["id"], proposal, workflows.ProposalDecision(decision="accept"), user=user
    )
    assert result["brief_updated"] is True
    assert workflows.get_project(project["id"])["brief"]["overview"] == "Client-approved scope"
    assert len(workflows.list_versions(project["id"], user=user)) == 2


def test_reject_proposal_does_not_change_brief(isolated_db):
    project = _project()
    proposal = _pending_proposal(project["id"], {"overview": "Unapproved scope"})
    result = workflows.decide_proposal(
        project["id"], proposal, workflows.ProposalDecision(decision="reject"), user=user
    )
    assert result["brief_updated"] is False
    assert workflows.get_project(project["id"])["brief"]["overview"] == "Initial scope"
    assert len(workflows.list_versions(project["id"])) == 1


def test_proposal_cannot_be_decided_twice(isolated_db):
    project = _project()
    proposal = _pending_proposal(project["id"], {"overview": "Accepted once"})
    decision = workflows.ProposalDecision(decision="accept")
    workflows.decide_proposal(project["id"], proposal, decision, user=user)
    with pytest.raises(HTTPException) as exc:
        workflows.decide_proposal(project["id"], proposal, decision, user=user)
    assert exc.value.status_code == 409



def test_client_reply_creates_pending_proposal_without_changing_active_brief(isolated_db, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    project = _project()
    result = workflows.interpret_client_reply(
        project["id"], workflows.ReplyCreate(reply_text="Please clarify the delivery date."), user=user
    )
    assert result["status"] == "pending_review"
    assert workflows.get_project(project["id"])["brief"]["overview"] == "Initial scope"
    proposals = workflows.list_proposals(project["id"], user=user)
    assert len(proposals) == 1
    assert proposals[0]["status"] == "pending"


def test_evidence_assessment_mock_mode_never_claims_verified_semantics(isolated_db, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    result = workflows.assess_claim_evidence(workflows.EvidenceAssessmentRequest(
        original_request="Build a small project dashboard for the team.",
        claims=["The dashboard must support user login."],
    ), user=user)
    assert result["human_review_required"] is True
    assert result["assessments"][0]["classification"] == "needs_clarification"
    assert result["assessments"][0]["evidence_valid"] is False


def test_evidence_direct_statement_requires_a_source_quote(isolated_db, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    result = workflows.assess_claim_evidence(workflows.EvidenceAssessmentRequest(
        original_request="Build a small project dashboard for the team.",
        claims=["The system uses biometric authentication."],
    ), user=user)
    assert result["assessments"][0]["classification"] != "directly_stated"


def test_fastapi_exposes_persistent_workflow_routes(isolated_db):
    from app.main import app

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    paths = set(app.openapi()["paths"])
    assert "/api/v1/projects" in paths
    assert "/api/v1/projects/{project_id}/replies" in paths
    assert "/api/v1/projects/{project_id}/proposals" in paths
    assert "/api/v1/evidence/assess" in paths


def test_authentication_and_project_tenant_isolation(isolated_db):
    from app.main import app

    client = TestClient(app)
    first = client.post("/api/v1/auth/register", json={
        "email": "owner@example.com", "password": "correct horse battery staple"
    })
    second = client.post("/api/v1/auth/register", json={
        "email": "other@example.com", "password": "another correct horse battery"
    })
    assert first.status_code == 201
    assert second.status_code == 201
    token_a = first.json()["access_token"]
    token_b = second.json()["access_token"]
    created = client.post("/api/v1/projects", headers={"Authorization": "Bearer " + token_a}, json={
        "name": "Private project",
        "original_request": "Build a private project workspace for my team.",
        "analysis": {},
        "brief": {"overview": "Private"},
    })
    assert created.status_code == 201
    project_id = created.json()["id"]
    assert client.get("/api/v1/projects", headers={"Authorization": "Bearer " + token_b}).json() == []
    hidden = client.get("/api/v1/projects/" + project_id, headers={"Authorization": "Bearer " + token_b})
    assert hidden.status_code == 404
    assert client.get("/api/v1/projects").status_code == 401


def test_duplicate_account_registration_is_rejected(isolated_db):
    from app.main import app

    client = TestClient(app)
    payload = {"email": "unique@example.com", "password": "long enough password"}
    assert client.post("/api/v1/auth/register", json=payload).status_code == 201
    assert client.post("/api/v1/auth/register", json=payload).status_code == 409
