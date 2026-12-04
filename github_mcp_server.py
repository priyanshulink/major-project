"""Separate MCP server exposing universal GitHub repository operations."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from github_integration import GitHubRepository, RepositoryContext


server = MCPServer("github-agent")


def _repository(owner: str, name: str, token: str, branch: str | None = None) -> GitHubRepository:
    return GitHubRepository(RepositoryContext(owner=owner, name=name, token=token, branch=branch))


@server.tool(name="github_validate_repository", description="Validate and inspect any authorized GitHub repository.")
def github_validate_repository(owner: str, name: str, token: str) -> str:
    return json.dumps(_repository(owner, name, token).repository_info())


@server.tool(name="github_get_repository_info", description="Get dynamic repository metadata, visibility, permissions, and default branch.")
def github_get_repository_info(owner: str, name: str, token: str) -> str:
    return json.dumps(_repository(owner, name, token).repository_info())


@server.tool(name="github_get_branches", description="List all branches in a runtime-selected repository.")
def github_get_branches(owner: str, name: str, token: str) -> str:
    return json.dumps(_repository(owner, name, token).branches())


@server.tool(name="github_get_repository_tree", description="Get the recursive directory tree for a repository branch.")
def github_get_repository_tree(owner: str, name: str, token: str, branch: str | None = None) -> str:
    return json.dumps(_repository(owner, name, token, branch).tree())


@server.tool(name="github_read_file", description="Read a text file from a runtime-selected repository.")
def github_read_file(owner: str, name: str, token: str, path: str, branch: str | None = None) -> str:
    return json.dumps(_repository(owner, name, token, branch).read_file(path))


@server.tool(name="github_create_file", description="Create a new file after explicit approval.")
def github_create_file(owner: str, name: str, token: str, path: str, content: str, commit_message: str, branch: str | None = None, approved: bool = False) -> str:
    return json.dumps(_repository(owner, name, token, branch).create_file(path, content, commit_message=commit_message, approved=approved))


@server.tool(name="github_update_file", description="Update an existing file after explicit approval.")
def github_update_file(owner: str, name: str, token: str, path: str, content: str, commit_message: str, branch: str | None = None, approved: bool = False) -> str:
    return json.dumps(_repository(owner, name, token, branch).update_file(path, content, commit_message=commit_message, approved=approved))


@server.tool(name="github_upload_multiple_files", description="Commit multiple files atomically after explicit approval.")
def github_upload_multiple_files(owner: str, name: str, token: str, files: dict[str, str], commit_message: str, branch: str | None = None, approved: bool = False) -> str:
    return json.dumps(_repository(owner, name, token, branch).upload_multiple_files(files, commit_message=commit_message, approved=approved))


@server.tool(name="github_create_branch", description="Create a new branch from a dynamic source branch.")
def github_create_branch(owner: str, name: str, token: str, branch: str, from_branch: str | None = None) -> str:
    return json.dumps(_repository(owner, name, token, from_branch).create_branch(branch, from_branch))


@server.tool(name="github_commit_changes", description="Commit a set of changes atomically after explicit approval.")
def github_commit_changes(owner: str, name: str, token: str, files: dict[str, str], commit_message: str, branch: str | None = None, approved: bool = False) -> str:
    return json.dumps(_repository(owner, name, token, branch).upload_multiple_files(files, commit_message=commit_message, approved=approved))


@server.tool(name="github_push_changes", description="Push approved file changes to a dynamic repository branch.")
def github_push_changes(owner: str, name: str, token: str, files: dict[str, str], commit_message: str, branch: str | None = None, approved: bool = False) -> str:
    return json.dumps(_repository(owner, name, token, branch).upload_multiple_files(files, commit_message=commit_message, approved=approved))


if __name__ == "__main__":
    server.run(transport="stdio")
