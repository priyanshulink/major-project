"""Focused tests for the universal GitHub integration."""

import unittest

from github_integration import GitHubRepository, RepositoryContext
from github_security import GitHubSecurityError, parse_repository_url, validate_upload_path
from github_staging import stage_files


class FakeGitHubRepository(GitHubRepository):
    def __init__(self):
        super().__init__(RepositoryContext("alice", "project", "token", "develop"))
        self.requests = []

    def _request(self, method, path, *, payload=None, accept="application/vnd.github+json"):
        self.requests.append((method, path, payload))
        if path == self.repository_path:
            return {
                "owner": {"login": "alice"},
                "name": "project",
                "full_name": "alice/project",
                "private": False,
                "visibility": "public",
                "default_branch": "develop",
                "permissions": {"pull": True, "push": True},
                "html_url": "https://github.com/alice/project",
            }
        if "/git/ref/heads/" in path:
            return {"object": {"sha": "base-ref"}}
        if path == f"{self.repository_path}/git/commits/base-ref":
            return {"tree": {"sha": "base-tree"}}
        if path.endswith("/git/blobs"):
            return {"sha": f"blob-{len(self.requests)}"}
        if path.endswith("/git/trees"):
            return {"sha": "new-tree"}
        if path.endswith("/git/commits"):
            return {"sha": "new-commit", "html_url": "https://github.com/alice/project/commit/new-commit"}
        if "/git/refs/heads/" in path and method == "PATCH":
            return {"object": {"sha": "new-commit"}}
        raise AssertionError(f"Unexpected request: {method} {path}")


class GitHubSecurityTests(unittest.TestCase):
    def test_dynamic_repository_url(self):
        self.assertEqual(parse_repository_url("https://github.com/user1/ml-project.git"), ("user1", "ml-project"))

    def test_rejects_non_github_and_traversal_paths(self):
        with self.assertRaises(GitHubSecurityError):
            parse_repository_url("https://example.com/user/project")
        with self.assertRaises(GitHubSecurityError):
            validate_upload_path("../secrets.py")
        with self.assertRaises(GitHubSecurityError):
            validate_upload_path(".env")

    def test_stages_multiple_files(self):
        staged = stage_files({"src/a.py": "print(1)", "README.md": "# Project"})
        self.assertEqual([item.path for item in staged], ["README.md", "src/a.py"])
        self.assertEqual(staged[0].status, "new")


class GitHubRepositoryTests(unittest.TestCase):
    def test_atomic_upload_uses_git_objects_and_requires_approval(self):
        repository = FakeGitHubRepository()
        with self.assertRaises(GitHubSecurityError):
            repository.upload_multiple_files({"src/a.py": "print(1)"}, commit_message="test")

        result = repository.upload_multiple_files(
            {"src/a.py": "print(1)", "README.md": "# Project"},
            commit_message="Add files",
            approved=True,
        )
        self.assertEqual(result["commit_sha"], "new-commit")
        self.assertEqual(result["branch"], "develop")
        self.assertEqual(result["files"], ["README.md", "src/a.py"])
        self.assertTrue(any(path.endswith("/git/trees") for _, path, _ in repository.requests))
        self.assertTrue(any(method == "PATCH" for method, _, _ in repository.requests))


if __name__ == "__main__":
    unittest.main()
