"""Pure helpers for preparing and previewing GitHub changes."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Mapping

from github_security import GitHubSecurityError, find_duplicate_paths, validate_upload_path


@dataclass(frozen=True)
class StagedFile:
    path: str
    content: str
    existing_content: str | None = None
    existing_sha: str | None = None

    @property
    def status(self) -> str:
        if self.existing_content is None:
            return "new"
        return "modified" if self.existing_content != self.content else "unchanged"

    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                (self.existing_content or "").splitlines(keepends=True),
                self.content.splitlines(keepends=True),
                fromfile=f"a/{self.path}",
                tofile=f"b/{self.path}",
            )
        )


def stage_files(files: Mapping[str, str]) -> list[StagedFile]:
    """Validate and normalize files before they are connected to GitHub."""
    if not files:
        raise GitHubSecurityError("Select or enter at least one file.")
    normalized: dict[str, str] = {}
    for path, content in files.items():
        safe_path = validate_upload_path(path)
        if safe_path in normalized:
            raise GitHubSecurityError(f"Duplicate file path: {safe_path}")
        normalized[safe_path] = content
    duplicates = find_duplicate_paths(normalized)
    if duplicates:
        raise GitHubSecurityError(f"Duplicate file paths: {', '.join(duplicates)}")
    return [StagedFile(path=path, content=content) for path, content in sorted(normalized.items())]
