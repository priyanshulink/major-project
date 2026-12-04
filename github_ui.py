"""Streamlit UI for the universal GitHub upload workflow."""

from __future__ import annotations

import streamlit as st

from github_integration import GitHubAPIError, GitHubRepository, RepositoryContext
from github_security import GitHubSecurityError, require_push_approval
from github_staging import StagedFile, stage_files


def _repository_from_state() -> GitHubRepository | None:
    context = st.session_state.get("github_context")
    if context is None:
        return None
    return GitHubRepository(context)


def _load_uploaded_files(uploaded_files, directory: str) -> dict[str, str]:
    files: dict[str, str] = {}
    for uploaded in uploaded_files or []:
        try:
            content = uploaded.getvalue().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GitHubSecurityError(f"{uploaded.name} is not valid UTF-8 text.") from exc
        path = f"{directory.strip('/')}/{uploaded.name}" if directory else uploaded.name
        files[path] = content
    return files


def _render_preview(repository: GitHubRepository, staged: list[StagedFile], branch: str) -> None:
    enriched: list[StagedFile] = []
    for item in staged:
        try:
            existing = repository.read_file(item.path, branch)
            enriched.append(
                StagedFile(
                    path=item.path,
                    content=item.content,
                    existing_content=existing["content"],
                    existing_sha=existing["sha"],
                )
            )
        except GitHubAPIError as exc:
            if "404" not in str(exc):
                raise
            enriched.append(item)

    st.session_state["github_staged_files"] = enriched
    st.markdown("#### Change Preview")
    st.dataframe(
        [
            {"File": item.path, "Status": item.status, "Changed": item.status != "unchanged"}
            for item in enriched
        ],
        hide_index=True,
        use_container_width=True,
    )
    for item in enriched:
        with st.expander(f"{item.status.title()}: {item.path}", expanded=item.status != "unchanged"):
            if item.status == "unchanged":
                st.info("No content changes detected.")
            else:
                st.code(item.diff() or "(binary or formatting-only change)", language="diff")


def render_github_integration() -> None:
    """Render the isolated GitHub integration section."""
    st.header("GitHub Integration")
    st.caption("Connect to any authorized GitHub repository at runtime. No repository is preconfigured.")

    with st.form("github_connection_form"):
        repository_url = st.text_input(
            "Repository URL",
            value=st.session_state.get("github_repository_url", ""),
            placeholder="https://github.com/owner/repository",
        )
        token = st.text_input(
            "Fine-grained GitHub token",
            type="password",
            help="Keep this token private. It is used only by the backend GitHub client.",
        )
        connect = st.form_submit_button("Connect Repository", type="primary")

    if connect:
        try:
            context = RepositoryContext.from_url(repository_url, token)
            repository = GitHubRepository(context)
            info = repository.repository_info()
            st.session_state["github_context"] = context
            st.session_state["github_repository_url"] = repository_url.strip()
            st.session_state["github_info"] = info
            st.session_state["github_branches"] = repository.branches()
            st.session_state["github_staged_files"] = []
            st.success(f"Connected to `{info['full_name']}`.")
        except (GitHubSecurityError, GitHubAPIError) as exc:
            st.error(str(exc))

    info = st.session_state.get("github_info")
    repository = _repository_from_state()
    if not info or repository is None:
        st.info("Enter a repository URL and token, then connect to continue.")
        return

    can_push = bool(info.get("can_push"))
    st.write(
        f"**Repository:** [{info.get('full_name')}]({info.get('html_url')})  \n"
        f"**Visibility:** `{info.get('visibility')}`  \n"
        f"**Default branch:** `{info.get('default_branch')}`  \n"
        f"**Push permission:** `{'available' if can_push else 'not available'}`"
    )
    if not can_push:
        st.warning("This token can read the repository but does not have push permission.")

    branches = st.session_state.get("github_branches", [])
    branch_names = [branch["name"] for branch in branches]
    default_branch = info.get("default_branch")
    selected_branch = st.selectbox(
        "Target branch",
        branch_names or [default_branch],
        index=(branch_names.index(default_branch) if default_branch in branch_names else 0),
    )
    create_branch = st.checkbox("Create a new branch before pushing")
    new_branch = st.text_input("New branch name", disabled=not create_branch)

    try:
        tree = repository.tree(selected_branch)
        directories = sorted(
            {item["path"].rsplit("/", 1)[0] for item in tree if item.get("type") == "blob" and "/" in item["path"]}
            | {""}
        )
    except GitHubAPIError as exc:
        st.error(str(exc))
        return

    directory = st.selectbox("Destination directory", directories)
    uploaded_files = st.file_uploader(
        "Upload one or more code files",
        type=["py", "js", "jsx", "ts", "tsx", "html", "css", "json", "sql", "md", "ipynb"],
        accept_multiple_files=True,
    )
    filename = st.text_input("Filename for pasted code", placeholder="analysis.py")
    pasted_code = st.text_area("Code editor", height=280, placeholder="Paste or edit code here...")

    if st.button("Generate Code with Gemini"):
        try:
            from github_code_generation import generate_code
            st.session_state["github_generated_code"] = generate_code(
                pasted_code or "Create a useful starter file.",
                filename.rsplit(".", 1)[-1] if "." in filename else "Python",
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Code generation failed: {exc}")

    generated_code = st.session_state.pop("github_generated_code", None)
    if generated_code is not None:
        pasted_code = st.text_area("Generated code", value=generated_code, height=280, key="github_generated_editor")

    files = _load_uploaded_files(uploaded_files, directory)
    if filename.strip() and pasted_code:
        pasted_path = f"{directory.strip('/')}/{filename.strip()}" if directory else filename.strip()
        files[pasted_path] = pasted_code

    commit_message = st.text_input("Commit message", value="Upload code through GitHub Integration")
    if st.button("Preview Changes", disabled=not files):
        try:
            staged = stage_files(files)
            _render_preview(repository, staged, selected_branch)
        except (GitHubSecurityError, GitHubAPIError) as exc:
            st.error(str(exc))

    staged_files = st.session_state.get("github_staged_files", [])
    if staged_files:
        overwrite = any(item.status == "modified" for item in staged_files)
        approved = st.checkbox(
            "I reviewed the changes and explicitly approve this push.",
            value=False,
        )
        if overwrite:
            st.warning("Existing files will be overwritten. Review the diff before approving.")
        if st.button("Push to GitHub", type="primary", disabled=not can_push or not approved):
            try:
                require_push_approval(approved)
                target_branch = selected_branch
                if create_branch:
                    if not new_branch.strip():
                        raise GitHubSecurityError("Enter a new branch name.")
                    created = repository.create_branch(new_branch, selected_branch)
                    target_branch = created["name"]
                result = repository.upload_multiple_files(
                    {item.path: item.content for item in staged_files if item.status != "unchanged"},
                    commit_message=commit_message,
                    branch=target_branch,
                    approved=approved,
                )
                st.success(f"Committed {len(result['files'])} file(s) to `{target_branch}`.")
                st.link_button("Open GitHub Commit", result["commit_url"])
                st.session_state["github_staged_files"] = []
            except (GitHubSecurityError, GitHubAPIError) as exc:
                st.error(str(exc))
