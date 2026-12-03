# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Topic Memory sharing across Scopes: creation, idempotence and refresh."""

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from powercontext.builtin.persistence.sqlite import SQLiteConfig
from powercontext.server.factory import create_server_app
from powercontext.server.settings import McpConfig, ServerSettings
from tests.e2e.test_access_control_regressions import _grant, _scope, _server


def _app(tmp_path: Path):
    return create_server_app(
        settings=ServerSettings(
            database=SQLiteConfig(url=f"sqlite+aiosqlite:///{tmp_path / 'sharing.db'}"),
            mcp=McpConfig(enabled=False),
        )
    )


def _named_scope(client: TestClient, name: str) -> str:
    response = client.post("/v1/scopes", json={"title": name, "summary": name, "idempotency_key": name})
    assert response.status_code == 201, response.text
    return response.json()["scope_id"]


def _content(word: str) -> dict[str, str]:
    return {"title": word, "summary": f"{word} summary", "detail": f"# {word}\n{word} recovery detail."}


def _create_topic(client: TestClient, scope: str, word: str):
    response = client.post(f"/v1/scopes/{scope}/artifacts", json={"family": "topic-memory", "content": _content(word)})
    assert response.status_code == 201, response.text
    return response


def _request(source: str, ref: dict[str, Any], target: str, key: str) -> dict[str, Any]:
    return {"source": {"scope_id": source, "artifact": ref}, "target_scope_id": target, "idempotency_key": key}


def _publication_count(database: Path) -> int:
    with sqlite3.connect(database) as connection:
        return connection.execute("SELECT count(*) FROM pc_artifact_publications").fetchone()[0]


def test_topic_sharing_creates_and_refreshes(tmp_path: Path) -> None:
    database = tmp_path / "sharing.db"
    with TestClient(_app(tmp_path)) as client:
        source, target = _named_scope(client, "topic-source"), _named_scope(client, "topic-target")
        created = _create_topic(client, source, "amber")
        path = created.headers["Location"]
        ref = {key: created.json()[key] for key in ("family", "artifact_id", "revision")}

        published = client.post("/v1/artifact-publications", json=_request(source, ref, target, "share-amber"))
        assert published.status_code == 201, published.text
        assert published.headers["X-Artifact-Publication-Result"] == "created"
        target_ref = published.json()["target"]["artifact"]
        assert _publication_count(database) == 1

        repeated = client.post("/v1/artifact-publications", json=_request(source, ref, target, "share-amber"))
        assert repeated.status_code == 201, repeated.text
        assert repeated.headers["X-Artifact-Publication-Result"] == "skipped"
        assert repeated.json() == published.json()
        assert _publication_count(database) == 1

        revised_source = client.put(
            path, headers={"If-Match": created.headers["ETag"]}, json={"content": _content("cobalt")}
        )
        assert revised_source.status_code == 200, revised_source.text
        refreshed = client.post(
            "/v1/artifact-publications",
            json=_request(source, {**ref, "revision": revised_source.json()["revision"]}, target, "share-amber"),
        )
        assert refreshed.status_code == 201, refreshed.text
        assert refreshed.headers["X-Artifact-Publication-Result"] == "replaced"
        refreshed_ref = refreshed.json()["target"]["artifact"]
        assert refreshed_ref["artifact_id"] == target_ref["artifact_id"]
        assert refreshed_ref["revision"] == target_ref["revision"] + 1
        assert refreshed.json()["content_digest"] != published.json()["content_digest"]
        exact = client.post("/v1/topic-memory/get", json={"scope_id": target, "artifact": refreshed_ref})
        assert exact.status_code == 200 and exact.json()["title"] == "cobalt", exact.text
        assert exact.json()["published_from"] == {
            "scope_id": source,
            "artifact_id": ref["artifact_id"],
            "revision": 2,
        }
        delayed_retry = client.post("/v1/artifact-publications", json=_request(source, ref, target, "share-amber"))
        assert delayed_retry.status_code == 201, delayed_retry.text
        assert delayed_retry.headers["X-Artifact-Publication-Result"] == "skipped"
        assert delayed_retry.json() == refreshed.json()
        latest = client.get(f"/v1/scopes/{target}/artifacts/topic-memory/{target_ref['artifact_id']}")
        assert latest.status_code == 200, latest.text
        assert latest.json()["revision"] == refreshed_ref["revision"]
        assert latest.json()["content"]["title"] == "cobalt"
        assert len(client.get(f"/v1/scopes/{target}/artifacts/topic-memory").json()["items"]) == 1
        assert _publication_count(database) == 1
        with sqlite3.connect(database) as connection:
            row = connection.execute(
                "SELECT source_revision, target_revision, content_digest FROM pc_artifact_publications"
            ).fetchone()
        assert row == (2, refreshed_ref["revision"], refreshed.json()["content_digest"])


def test_topic_sharing_reuses_existing_content_across_sources(tmp_path: Path) -> None:
    database = tmp_path / "sharing.db"
    with TestClient(_app(tmp_path)) as client:
        source, middle, target = (
            _named_scope(client, "topic-source"),
            _named_scope(client, "topic-middle"),
            _named_scope(client, "topic-target"),
        )
        created = _create_topic(client, source, "amber")
        ref = {key: created.json()[key] for key in ("family", "artifact_id", "revision")}

        direct = client.post("/v1/artifact-publications", json=_request(source, ref, target, "share-direct"))
        assert direct.status_code == 201, direct.text
        assert direct.headers["X-Artifact-Publication-Result"] == "created"

        forward = client.post("/v1/artifact-publications", json=_request(source, ref, middle, "share-middle"))
        assert forward.status_code == 201, forward.text
        middle_ref = forward.json()["target"]["artifact"]

        # The same Topic reaches the target again through its copy in another Scope.
        via_copy = client.post("/v1/artifact-publications", json=_request(middle, middle_ref, target, "share-via-copy"))
        assert via_copy.status_code == 201, via_copy.text
        assert via_copy.headers["X-Artifact-Publication-Result"] == "skipped"
        assert via_copy.json() == direct.json()
        assert len(client.get(f"/v1/scopes/{target}/artifacts/topic-memory").json()["items"]) == 1
        assert _publication_count(database) == 2


def test_experience_publication_still_requires_target_scope_admin(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with _server(tmp_path) as (_, client, _):
            source = await _scope(client)
            destination = await client.post(
                "/v1/scopes",
                json={
                    "title": "Experience target",
                    "summary": "Publication authority",
                    "idempotency_key": "exp-target",
                },
            )
            target = destination.json()["scope_id"]
            created = await client.post(
                f"/v1/scopes/{source}/artifacts",
                json={
                    "family": "experience",
                    "content": {
                        "situation": "A shared result crosses a Scope.",
                        "action": "Publish the exact approved Experience.",
                        "outcome": "The target can read it.",
                        "lesson": "Keep publication authority explicit.",
                    },
                },
            )
            assert created.status_code == 201, created.text
            await _grant(client, source, "publisher", "scope.contributor")
            await _grant(client, target, "publisher", "scope.contributor")
            request = {
                "source": {
                    "scope_id": source,
                    "artifact": {key: created.json()[key] for key in ("family", "artifact_id", "revision")},
                },
                "target_scope_id": target,
                "idempotency_key": "experience-share",
            }
            publisher = {"Authorization": "Bearer publisher"}

            # The reader/contributor levels cannot share, and the target still needs Scope admin.
            assert (await client.post("/v1/artifact-publications", headers=publisher, json=request)).status_code == 403
            await _grant(client, source, "publisher", "scope.admin")
            assert (await client.post("/v1/artifact-publications", headers=publisher, json=request)).status_code == 403
            await _grant(client, target, "publisher", "scope.admin")
            published = await client.post("/v1/artifact-publications", headers=publisher, json=request)
            assert published.status_code == 201, published.text

    asyncio.run(scenario())


@pytest.mark.parametrize("family", ["experience", "skill"])
def test_non_topic_publication_resolution_keeps_target_scope_admin(family: str) -> None:
    from powercontext.builtin.authz.models import AccessAction
    from powercontext.server.app import _publish_artifact_access

    checks = _publish_artifact_access(
        {
            "source": {"scope_id": "source", "artifact": {"family": family, "artifact_id": "shared"}},
            "target_scope_id": "target",
        },
        "deployment",
    )
    assert checks[-1][0] == AccessAction.SCOPE_ADMIN
    assert checks[-1][1].scope_id == "target"

    topic_checks = _publish_artifact_access(
        {
            "source": {"scope_id": "source", "artifact": {"family": "topic-memory", "artifact_id": "shared"}},
            "target_scope_id": "target",
        },
        "deployment",
    )
    assert {action for action, _ in topic_checks} == {AccessAction.SCOPE_CONTRIBUTE}
