"""Security helpers for user-supplied GitHub repository operations."""

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath
from typing import Iterable
from urllib.parse import urlparse


class GitHubSecurityError(ValueError):
    """Raised when a GitHub operation contains unsafe user input."""


_GITHUB_HOSTS = {"github.com", "www.github.com"}
_ALLOWED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".htm", ".css",
    ".json", ".sql", ".md", ".markdown", ".ipynb",
}
_SENSITIVE_NAMES = {
    ".env", ".env.local", ".env.production", ".env.development",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
}
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".secret")


def parse_repository_url(repository_url: str) -> tuple[str, str]:
    """Validate a GitHub HTTPS URL and return its owner and repository name."""
    if not isinstance(repository_url, str) or not repository_url.strip():
        raise GitHubSecurityError("Repository URL is required.")

    parsed = urlparse(repository_url.strip())
    if parsed.scheme != "https" or parsed.netloc.lower() not in _GITHUB_HOSTS:
        raise GitHubSecurityError("Use an HTTPS URL hosted on github.com.")
    if parsed.query or parsed.fragment:
        raise GitHubSecurityError("Repository URLs must not contain query parameters or fragments.")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise GitHubSecurityError("Repository URL must have the form https://github.com/owner/repository.")

    owner, name = parts
    if name.endswith(".git"):
        name = name[:-4]
    identifier = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?$")
    if not identifier.fullmatch(owner) or not identifier.fullmatch(name):
        raise GitHubSecurityError("Repository owner or name contains invalid characters.")
    return owner, name


def validate_repository_path(path: str) -> str:
    """Return a normalized repository-relative POSIX path."""
    if not isinstance(path, str) or not path.strip():
        raise GitHubSecurityError("A destination path is required.")
    normalized = path.strip().replace("\\", "/").lstrip("/")
    pure_path = PurePosixPath(normalized)
    if normalized.startswith("../") or normalized == ".." or ".." in pure_path.parts:
        raise GitHubSecurityError("Path traversal is not allowed.")
    if pure_path.is_absolute() or any(part in {"", "."} for part in pure_path.parts):
        raise GitHubSecurityError("Destination path is invalid.")
    return str(pure_path)


def is_sensitive_path(path: str) -> bool:
    """Return whether a repository path is commonly used for secrets."""
    basename = PurePosixPath(path).name.lower()
    return (
        basename in _SENSITIVE_NAMES
        or basename.endswith(_SENSITIVE_SUFFIXES)
        or basename.startswith(".env.")
        or basename.endswith(".pem")
    )


def validate_upload_path(path: str, *, allow_sensitive: bool = False) -> str:
    """Validate a path and restrict uploads to supported source/document formats."""
    normalized = validate_repository_path(path)
    if not allow_sensitive and is_sensitive_path(normalized):
        raise GitHubSecurityError(f"Sensitive file uploads are blocked: {normalized}")
    extension = os.path.splitext(normalized)[1].lower()
    if extension not in _ALLOWED_EXTENSIONS:
        raise GitHubSecurityError(
            f"Unsupported file type '{extension or '(none)'}'. "
            f"Supported types: {', '.join(sorted(_ALLOWED_EXTENSIONS))}."
        )
    return normalized


def find_duplicate_paths(paths: Iterable[str]) -> list[str]:
    """Return duplicate paths using case-insensitive repository comparisons."""
    seen: set[str] = set()
    duplicates: set[str] = set()
    for path in paths:
        key = path.casefold()
        if key in seen:
            duplicates.add(path)
        seen.add(key)
    return sorted(duplicates)


def require_push_approval(approved: bool) -> None:
    """Require an explicit UI approval before mutating GitHub."""
    if approved is not True:
        raise GitHubSecurityError("Explicit approval is required before pushing changes.")
