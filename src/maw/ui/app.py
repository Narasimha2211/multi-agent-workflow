"""The UI. Run with ``make ui``. Streamlit runs this file from the top after every click."""

from __future__ import annotations

from uuid import UUID, uuid4

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from maw.schemas.api import ApprovalView, WorkflowDetail
from maw.schemas.approval import ReviewApproval, ToolCallApproval, UnknownOutcomeApproval
from maw.schemas.events import RunEvent, RunStatusChanged
from maw.settings import get_settings
from maw.ui.client import ApiClient, ApiError
from maw.ui.text import describe, shorten, status_label, visible_json, without_images

RUNS, APPROVALS = "Runs", "Approvals"


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Workflows", page_icon="🧭", layout="wide")
    with st.sidebar:
        st.title("🧭 Workflows")
        # Kept only in this browser session. It is sent to nobody but the API.
        key = st.text_input("API key", type="password", key="api_key", placeholder="maw_...").strip()
        view = st.radio("View", [RUNS, APPROVALS], key="view")
    if not key:
        st.info("Enter an API key to begin. Create one with `make api-key`.")
        return
    if not key.isascii():
        st.error("That is not an API key.")
        return
    if notice := st.session_state.pop("notice", None):
        st.warning(without_images(notice))

    client = ApiClient(get_settings().api_url, key)
    try:
        if view == APPROVALS:
            _approvals_page(client)
        elif (run_id := _selected_run()) is not None:
            _run_page(client, run_id)
        else:
            _runs_page(client)
    except ApiError as exc:
        st.error(without_images(str(exc)))


# --- navigation ---


def _selected_run() -> UUID | None:
    """From the address bar, so a run can be bookmarked and shared."""
    try:
        return UUID(st.query_params.get("run", ""))
    except ValueError:
        return None


def _open_run(run_id: UUID) -> None:
    st.query_params["run"] = str(run_id)
    st.session_state["view"] = RUNS


def _close_run() -> None:
    st.query_params.pop("run", None)


# --- runs ---


def _runs_page(client: ApiClient) -> None:
    st.header("New run")
    with st.form("submit", border=False):
        goal = st.text_area("Goal", max_chars=20_000, placeholder="What should the agents do?").strip()
        submitted = st.form_submit_button("Start", type="primary")
    if submitted and goal:
        # The same goal keeps its key until it succeeds, so a double click or a retry starts one run.
        draft = st.session_state.get("draft")
        if draft is None or draft[0] != goal:
            draft = st.session_state["draft"] = (goal, str(uuid4()))
        run = client.submit(*draft)
        del st.session_state["draft"]
        st.query_params["run"] = str(run.id)
        st.rerun()
    elif submitted:
        st.warning("Enter a goal first.")

    st.header("Recent runs")
    st.button("Refresh", key="refresh")
    before: UUID | None = st.session_state.get("before")
    page = client.runs(before)
    if not page.items:
        st.caption("No runs yet.")
    for item in page.items:
        status, goal_column, created, action = st.columns([2, 6, 2, 1.3], vertical_alignment="center")
        status.text(status_label(item.status))
        goal_column.text(shorten(item.goal))
        created.text(f"{item.created_at:%d %b %H:%M} UTC")
        action.button("Open", key=f"open:{item.id}", on_click=_open_run, args=(item.id,))
    newest, older = st.columns(2)
    if before is not None:
        newest.button("Newest", on_click=_show_before, args=(None,))
    if page.next_cursor is not None:
        older.button("Older", on_click=_show_before, args=(page.next_cursor,))


def _show_before(cursor: UUID | None) -> None:
    st.session_state["before"] = cursor


def _run_page(client: ApiClient, run_id: UUID) -> None:
    st.button("← All runs", on_click=_close_run)
    run = client.run(run_id)
    st.header(status_label(run.status))
    st.text(run.goal)
    st.caption(f"{run.tokens_used:,} of {run.limits.max_tokens:,} tokens used · {run.id}")

    if not run.status.is_terminal and st.button("Cancel run"):
        client.cancel(run_id)
        st.session_state["notice"] = "Cancelling. A running step finishes first."
        st.rerun()
    if run.error:
        st.error(without_images(run.error))
    if run.pending_approval_id is not None:
        for approval in client.approvals(run_id).items:
            _approval_card(client, approval)
    if run.final_output:
        st.subheader("Result")
        with st.container(border=True):
            st.markdown(without_images(run.final_output))
    st.subheader("Timeline")
    # The fragment runs again by itself, without the rest of the page, until the run has ended.
    st.fragment(_timeline, run_every=None if run.status.is_terminal else 1.0)(client, run)


def _timeline(client: ApiClient, run: WorkflowDetail) -> None:
    """Shows known events, then follows the live stream. Reloads the page when the status changes."""
    if st.session_state.get("events_of") != run.id:
        st.session_state["events_of"] = run.id
        st.session_state["events"] = []
    events: list[RunEvent] = st.session_state["events"]
    box = st.container(gap=None)
    for event in events:
        _show(box, event)
    status_changed = False
    try:
        for event in client.events(run.id, after=events[-1].seq if events else 0):
            events.append(event)
            _show(box, event)
            if isinstance(event.data, RunStatusChanged):
                status_changed = event.data.status is not run.status
                if status_changed and event.data.status.is_terminal:
                    break
    except ApiError as exc:
        st.error(without_images(str(exc)))
        return
    if status_changed:
        st.rerun(scope="app")


def _show(box: DeltaGenerator, event: RunEvent) -> None:
    if (line := describe(event)) is not None:
        box.text(f"{event.created_at:%H:%M:%S}  {line}")


# --- approvals ---


def _approvals_page(client: ApiClient) -> None:
    st.header("Waiting for a decision")
    st.button("Refresh", key="refresh")
    page = client.approvals()
    if not page.items:
        st.caption("Nothing is waiting.")
    for approval in page.items:
        _approval_card(client, approval)
        st.button("Open run", key=f"open:{approval.id}", on_click=_open_run, args=(approval.run_id,))
    if page.next_cursor is not None:
        st.caption("There are more. Older ones appear as you decide these.")


def _approval_card(client: ApiClient, approval: ApprovalView) -> None:
    with st.form(f"approval:{approval.id}"):
        match approval.payload:
            case ToolCallApproval(tool_name=name, args=args):
                st.subheader(f"Allow the agent to run {name}?")
                st.code(visible_json(args), language="json", wrap_lines=True)
                labels = "Run it", "Do not run it"
            case UnknownOutcomeApproval(tool_name=name, args=args):
                st.subheader(f"Did {name} take effect?")
                st.write(
                    "The call started, but its result was lost. It will not be repeated. "
                    "Check the real outcome before you answer."
                )
                st.code(visible_json(args), language="json", wrap_lines=True)
                labels = "Yes, it took effect", "No, it did not"
            case ReviewApproval(task_id=task_id, output=output, review=review):
                st.subheader(f"Is the result of {task_id} good enough?")
                st.caption(f"The reviewer was {review.confidence:.0%} confident.")
                st.text(review.feedback)
                with st.container(border=True):
                    st.markdown(without_images(output))
                labels = "Accept", "Reject"
                st.caption("Rejecting with feedback asks for a new version. Without it, the run ends.")
        st.caption(f"Expires {approval.expires_at:%d %b %H:%M} UTC")
        feedback = f"feedback:{approval.id}"
        st.text_area("Feedback for the agent (optional)", max_chars=4_000, key=feedback)
        for column, label, approved in zip(st.columns(2), labels, (True, False), strict=True):
            column.form_submit_button(
                label,
                type="primary" if approved else "secondary",
                on_click=_decide,
                args=(client, approval.id, approved, feedback),
            )


def _decide(client: ApiClient, approval_id: UUID, approved: bool, feedback_key: str) -> None:
    """A callback, so it runs even if the approval was decided elsewhere and its card is no longer drawn."""
    feedback = st.session_state[feedback_key].strip() or None
    try:
        client.decide(approval_id, approved=approved, feedback=feedback)
    except ApiError as exc:
        st.session_state["notice"] = f"Your decision was not recorded: {exc}"


if __name__ == "__main__":
    main()
