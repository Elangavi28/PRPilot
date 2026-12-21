"""Streamlit Human-in-the-Loop Approval Dashboard for PRPilot."""

import os

import httpx
import streamlit as st

API_URL = os.getenv("PRPILOT_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="PRPilot Approval Dashboard", layout="wide")
st.title("PRPilot — Human Approval Dashboard")
st.caption("Review AI-generated PR reviews and issue triage drafts before posting to GitHub.")


def fetch_metrics() -> dict:
    resp = httpx.get(f"{API_URL}/drafts/metrics", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def fetch_drafts(status_filter: str) -> list[dict]:
    resp = httpx.get(f"{API_URL}/drafts", params={"status": status_filter}, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def fetch_draft_detail(draft_id: int) -> dict:
    resp = httpx.get(f"{API_URL}/drafts/{draft_id}", timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def fetch_draft_diff(draft_id: int) -> str:
    resp = httpx.get(f"{API_URL}/drafts/{draft_id}/diff", timeout=20.0)
    resp.raise_for_status()
    return resp.json().get("diff", "")


with st.sidebar:
    st.header("Queue")
    status_filter = st.selectbox("Filter by status", ["pending", "posted", "rejected", "all"])
    if st.button("Refresh"):
        st.rerun()

try:
    metrics = fetch_metrics()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pending Queue", metrics["pending_count"])
    m2.metric("Total Reviewed", metrics["reviewed_count"])
    m3.metric("Approval Rate", f"{metrics['approval_rate']:.0%}")
    m4.metric("Edit Rate", f"{metrics['edit_rate']:.0%}")
except Exception:
    pass

try:
    drafts = fetch_drafts(status_filter)
except Exception as exc:
    st.error(f"Could not connect to PRPilot API at {API_URL}: {exc}")
    st.stop()

if not drafts:
    st.info(f"No drafts found with status '{status_filter}'.")
    st.stop()

options = {
    f"#{d['id']} | {d['repo']}#{d['item_number']} ({d['draft_type']}) [{d['status']}]": d["id"]
    for d in drafts
}
selected_label = st.sidebar.radio("Select a draft", list(options.keys()))
selected_id = options[selected_label]

detail = fetch_draft_detail(selected_id)

st.subheader(
    f"Draft #{detail['id']} — {detail['repo']} #{detail['item_number']} ({detail['draft_type']})"
)
st.write(f"**Status:** `{detail['status']}` | **Run ID:** `{detail['run_id']}`")

if detail.get("error_message"):
    st.warning(f"Run warnings: {detail['error_message']}")

left_col, right_col = st.columns(2)

with left_col:
    if detail["draft_type"] == "pr_review":
        st.markdown("### Findings")
        findings = detail.get("findings") or []
        if not findings:
            st.success("No issues found.")
        else:
            for item in findings:
                file_name = item.get("file", "")
                loc = f"{file_name}:{item.get('line')}" if item.get("line") else file_name
                st.markdown(
                    f"- **[{str(item.get('severity', '')).upper()} | {item.get('category', '')}]** "
                    f"`{loc}` — {item.get('explanation', '')}"
                )

        st.markdown("### PR Diff")
        diff_text = fetch_draft_diff(selected_id)
        st.code(diff_text or "(empty diff)", language="diff")
    else:
        st.markdown("### Suggested Labels")
        labels = detail.get("suggested_labels") or []
        st.write(", ".join(f"`{lbl}`" for lbl in labels) if labels else "_None_")

with right_col:
    st.markdown("### Draft Comment (Editable)")
    edited_comment = st.text_area(
        "Comment to post on GitHub",
        value=detail["content"],
        height=320,
        key=f"comment_{selected_id}",
    )

    labels_input = ""
    if detail["draft_type"] == "issue_triage":
        labels_input = st.text_input(
            "Labels to apply (comma-separated)",
            value=", ".join(detail.get("suggested_labels") or []),
            key=f"labels_{selected_id}",
        )

    reviewer_note = st.text_input("Optional reviewer note", key=f"note_{selected_id}")

    is_pending = detail["status"] == "pending"
    btn_col1, btn_col2 = st.columns(2)

    with btn_col1:
        if st.button("Approve & Post to GitHub", type="primary", disabled=not is_pending):
            payload: dict = {
                "edited_content": edited_comment,
                "reviewer_note": reviewer_note or None,
            }
            if detail["draft_type"] == "issue_triage":
                payload["labels"] = [
                    lbl.strip() for lbl in labels_input.split(",") if lbl.strip()
                ]
            try:
                resp = httpx.post(
                    f"{API_URL}/drafts/{selected_id}/approve",
                    json=payload,
                    timeout=30.0,
                )
                resp.raise_for_status()
                st.success("Approved and posted to GitHub!")
                st.rerun()
            except Exception as exc:
                st.error(f"Approval failed: {exc}")

    with btn_col2:
        if st.button("Reject", disabled=not is_pending):
            try:
                resp = httpx.post(
                    f"{API_URL}/drafts/{selected_id}/reject",
                    json={
                        "edited_content": edited_comment,
                        "reviewer_note": reviewer_note or None,
                    },
                    timeout=15.0,
                )
                resp.raise_for_status()
                st.warning("Draft rejected. Nothing was posted to GitHub.")
                st.rerun()
            except Exception as exc:
                st.error(f"Reject failed: {exc}")
