"""Universal GitHub repository integration using the GitHub REST API."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from github_security import (
    GitHubSecurityError,
    parse_repository_url,
    require_push_approval,
    validate_repository_path,
    validate_upload_path,
)


class GitHubAPIError(RuntimeError):
    """Raised when GitHub rejects or cannot complete an API request."""


@dataclass(frozen=True)
class RepositoryContext:
    """Runtime repository and authentication context."""

    owner: str
    name: str
    token: str
    branch: str | None = None

    @classmethod
    def from_url(cls, repository_url: str, token: str, branch: str | None = None) -> "RepositoryContext":
        owner, name = parse_repository_url(repository_url)
        if not token or not token.strip():
            raise GitHubSecurityError("A GitHub token is required for repository operations.")
        return cls(owner=owner, name=name, token=token.strip(), branch=branch)


class GitHubRepository:
    """Perform authenticated operations against one dynamically selected repository."""

    API_ROOT = "https://api.github.com"

    def __init__(self, context: RepositoryContext, timeout: int = 30) -> None:
        self.context = context
        self.timeout = timeout

    @property
    def repository_path(self) -> str:
        return f"/repos/{quote(self.context.owner)}/{quote(self.context.name)}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        accept: str = "application/vnd.github+json",
    ) -> Any:
        url = f"{self.API_ROOT}{path}"
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MCP-Data-Analytics-GitHub-Integration",
        }
        if self.context.token:
            headers["Authorization"] = f"Bearer {self.context.token}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body else {}
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                details = json.loads(body)
            except json.JSONDecodeError:
                details = {}
            message = details.get("message", body or exc.reason)
            if exc.code == 403 and "rate" in str(message).lower():
                message = "GitHub API rate limit reached. Try again later."
            raise GitHubAPIError(f"GitHub API request failed ({exc.code}): {message}") from exc
        except URLError as exc:
            raise GitHubAPIError(f"Could not reach GitHub: {exc.reason}") from exc

    def repository_info(self) -> dict[str, Any]:
        """Return metadata, permissions, visibility, and default branch."""
        info = self._request("GET", self.repository_path)
        return {
            "owner": info.get("owner", {}).get("login", self.context.owner),
            "name": info.get("name", self.context.name),
            "full_name": info.get("full_name"),
            "description": info.get("description"),
            "private": bool(info.get("private")),
            "visibility": info.get("visibility") or ("private" if info.get("private") else "public"),
            "default_branch": info.get("default_branch"),
            "permissions": info.get("permissions") or {},
            "can_push": bool((info.get("permissions") or {}).get("push")),
            "html_url": info.get("html_url"),
            "size": info.get("size"),
        }

    def branches(self) -> list[dict[str, Any]]:
        """Return all available branches, following GitHub pagination."""
        results: list[dict[str, Any]] = []
        page = 1
        while True:
            batch = self._request("GET", f"{self.repository_path}/branches?per_page=100&page={page}")
            if not batch:
                break
            results.extend({"name": item["name"], "protected": bool(item.get("protected"))} for item in batch)
            if len(batch) < 100:
                break
            page += 1
        return results

    def resolve_branch(self, branch: str | None = None) -> str:
        """Resolve an explicit branch or the repository's dynamic default branch."""
        selected = branch or self.context.branch
        if selected:
            return validate_repository_path(selected)
        return str(self.repository_info()["default_branch"])

    def tree(self, branch: str | None = None) -> list[dict[str, Any]]:
        """Return the recursive directory tree for a branch."""
        selected = self.resolve_branch(branch)
        result = self._request(
            "GET",
            f"{self.repository_path}/git/trees/{quote(selected, safe='')}?recursive=1",
        )
        return result.get("tree", [])

    def read_file(self, path: str, branch: str | None = None) -> dict[str, Any]:
        """Read a file and return decoded content plus its Git blob SHA."""
        safe_path = validate_repository_path(path)
        selected = self.resolve_branch(branch)
        result = self._request(
            "GET",
            f"{self.repository_path}/contents/{quote(safe_path, safe='/')}?ref={quote(selected, safe='')}",
        )
        if isinstance(result, list) or result.get("type") != "file":
            raise GitHubAPIError(f"'{safe_path}' is not a file.")
        raw = base64.b64decode(result.get("content", "").replace("\n", ""))
        return {
            "path": safe_path,
            "sha": result.get("sha"),
            "content": raw.decode("utf-8"),
            "size": result.get("size", len(raw)),
            "html_url": result.get("html_url"),
        }

    def create_branch(self, branch: str, from_branch: str | None = None) -> dict[str, Any]:
        """Create a branch from a dynamically resolved source branch."""
        safe_branch = validate_repository_path(branch)
        source = self.resolve_branch(from_branch)
        source_ref = self._request("GET", f"{self.repository_path}/git/ref/heads/{quote(source, safe='')}")
        result = self._request(
            "POST",
            f"{self.repository_path}/git/refs",
            payload={"ref": f"refs/heads/{safe_branch}", "sha": source_ref["object"]["sha"]},
        )
        return {"name": safe_branch, "sha": result["object"]["sha"]}

    def upload_multiple_files(
        self,
        files: Mapping[str, str],
        *,
        commit_message: str,
        branch: str | None = None,
        approved: bool = False,
    ) -> dict[str, Any]:
        """Commit multiple files atomically using Git blobs, trees, and commits."""
        require_push_approval(approved)
        if not commit_message or not commit_message.strip():
            raise GitHubSecurityError("A commit message is required.")
        if not files:
            raise GitHubSecurityError("At least one file is required.")

        selected = self.resolve_branch(branch)
        normalized_files: dict[str, str] = {}
        for path, content in files.items():
            safe_path = validate_upload_path(path)
            if safe_path in normalized_files:
                raise GitHubSecurityError(f"Duplicate file path: {safe_path}")
            normalized_files[safe_path] = content

        ref = self._request("GET", f"{self.repository_path}/git/ref/heads/{quote(selected, safe='')}")
        base_commit_sha = ref["object"]["sha"]
        base_commit = self._request("GET", f"{self.repository_path}/git/commits/{base_commit_sha}")
        blobs = []
        for path, content in normalized_files.items():
            blob = self._request(
                "POST",
                f"{self.repository_path}/git/blobs",
                payload={"content": content, "encoding": "utf-8"},
            )
            blobs.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})

        tree = self._request(
            "POST",
            f"{self.repository_path}/git/trees",
            payload={"base_tree": base_commit["tree"]["sha"], "tree": blobs},
        )
        commit = self._request(
            "POST",
            f"{self.repository_path}/git/commits",
            payload={
                "message": commit_message.strip(),
                "tree": tree["sha"],
                "parents": [base_commit_sha],
            },
        )
        self._request(
            "PATCH",
            f"{self.repository_path}/git/refs/heads/{quote(selected, safe='')}",
            payload={"sha": commit["sha"], "force": False},
        )
        repo_info = self.repository_info()
        return {
            "commit_sha": commit["sha"],
            "commit_url": commit.get("html_url")
            or f"{repo_info.get('html_url')}/commit/{commit['sha']}",
            "branch": selected,
            "files": sorted(normalized_files),
        }

    def create_file(
        self,
        path: str,
        content: str,
        *,
        commit_message: str,
        branch: str | None = None,
        approved: bool = False,
    ) -> dict[str, Any]:
        """Create a new file through the atomic multi-file implementation."""
        return self.upload_multiple_files(
            {path: content},
            commit_message=commit_message,
            branch=branch,
            approved=approved,
        )

    def update_file(
        self,
        path: str,
        content: str,
        *,
        commit_message: str,
        branch: str | None = None,
        approved: bool = False,
    ) -> dict[str, Any]:
        """Update an existing file after verifying it exists."""
        self.read_file(path, branch)
        return self.upload_multiple_files(
            {path: content},
            commit_message=commit_message,
            branch=branch,
            approved=approved,
        )


def validate_repository(repository_url: str, token: str) -> dict[str, Any]:
    """Connect to a runtime-supplied repository and return its metadata."""
    return GitHubRepository(RepositoryContext.from_url(repository_url, token)).repository_info()
