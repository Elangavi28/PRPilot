# PRPilot: GitHub PR Review & Issue Triage Agent

PRPilot is a human-in-the-loop multi-agent system built with **FastAPI**, **LangGraph**, **Gemini (`google-genai`)**, **GitHub MCP + PyGithub**, **PostgreSQL/SQLAlchemy**, and **Streamlit**.

When a Pull Request or Issue is opened on a GitHub repository, PRPilot:
1. Verifies the GitHub webhook signature (`X-Hub-Signature-256`).
2. Fetches the PR diff or issue context (read-only).
3. Runs a multi-agent LangGraph workflow to review code or triage the issue.
4. Saves a **pending Draft** and pauses at a human-in-the-loop interrupt.
5. Posts the comment or labels to GitHub **only after a human approves it** on the Streamlit dashboard.

PRPilot **never** merges, closes, or pushes code by itself.

---

## Demo

![PRPilot Demo Placeholder](docs/demo-placeholder.gif)
*(Placeholder: replace with a screen recording of a PR webhook creating a pending draft and approving it in the Streamlit dashboard.)*

---

## Architecture

```mermaid
flowchart LR
    GH["GitHub Webhook"] -->|"POST /webhook/github (HMAC-SHA256)"| API["FastAPI Backend"]
    API -->|"BackgroundTasks"| Router["LangGraph: router"]
    Router -->|"pull_request"| Planner["pr_planner (diff + guardrails + RAG)"]
    Planner --> Reviewer["code_reviewer (Gemini structured output)"]
    Router -->|"issues"| Triager["issue_triager (labels, priority, duplicates)"]
    Reviewer --> Summarizer["summarizer"]
    Triager --> Summarizer
    Summarizer -->|"interrupt_before"| Approval["human_approval (Paused Checkpoint)"]
    Approval -->|"Draft (pending)"| DB[("PostgreSQL / SQLite")]
    UI["Streamlit Dashboard"] -->|"GET /drafts & POST /drafts/{id}/approve"| API
    API -->|"GitHubTools (allow_writes=True)"| GHWrite["GitHub Comment / Labels"]
```

---

## Setup Guide

### Option A: Local Development
1. **Create environment file:**
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY`, `GITHUB_TOKEN`, and `GITHUB_WEBHOOK_SECRET` in `.env`.

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the FastAPI backend:**
   ```bash
   python -m uvicorn app.main:app --reload
   ```

4. **Run the Streamlit approval dashboard (second terminal):**
   ```bash
   python -m streamlit run dashboard/app.py
   ```
   Open `http://localhost:8501`.

### Option B: Docker Compose (API + PostgreSQL + Dashboard)
```bash
docker compose up -d --build
```
- API Health: `http://localhost:8000/health`
- Dashboard: `http://localhost:8501`

For `ngrok` local webhook testing and AWS EC2 + Nginx deployment, see [docs/deployment.md](docs/deployment.md).

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key | `""` |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `GITHUB_TOKEN` | GitHub Personal Access Token | `""` |
| `GITHUB_WEBHOOK_SECRET` | Secret for `X-Hub-Signature-256` verification | `""` |
| `GITHUB_MCP_ENABLED` | Try GitHub MCP server before PyGithub fallback | `true` |
| `GITHUB_MCP_COMMAND` | Command used to launch GitHub MCP server | `npx` |
| `DATABASE_URL` | SQLAlchemy DB URL (`sqlite:///...` or `postgresql+psycopg://...`) | `sqlite:///./prpilot.db` |
| `APP_ENV` | Environment name (`development`, `test`, `production`) | `development` |
| `LOG_LEVEL` | Python logging level | `INFO` |
| `TRACING_ENABLED` | Enable Langfuse node tracing | `false` |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key (optional) | `""` |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key (optional) | `""` |
| `LANGFUSE_HOST` | Langfuse server URL | `https://cloud.langfuse.com` |

---

## Evaluation Results

Run the benchmark on the 10-PR dataset (`app/evals/dataset/sample_prs.json`):

```bash
# Offline dry-run heuristic baseline
python -m app.evals.run_evals --dry-run

# Full Gemini evaluation (requires GEMINI_API_KEY)
python -m app.evals.run_evals
```

Sample `--dry-run` output (offline heuristic stub):

| PR ID | Expected | Predicted | TP | FP | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| `pr_01_sql_injection` | 1 | 1 | 1 | 0 | 100.0% | 100.0% |
| `pr_02_eval_rce` | 1 | 1 | 1 | 0 | 100.0% | 100.0% |
| `pr_03_division_by_zero` | 1 | 0 | 0 | 0 | 0.0% | 0.0% |
| `pr_04_mutable_default_arg` | 1 | 0 | 0 | 0 | 0.0% | 0.0% |
| `pr_05_n_plus_one_query` | 1 | 0 | 0 | 0 | 0.0% | 0.0% |
| `pr_06_hardcoded_secret` | 1 | 0 | 0 | 0 | 0.0% | 0.0% |
| `pr_07_bare_except` | 1 | 0 | 0 | 0 | 0.0% | 0.0% |
| `pr_08_missing_tests` | 1 | 0 | 0 | 0 | 0.0% | 0.0% |
| `pr_09_clean_helper` | 0 | 0 | 0 | 0 | 100.0% | 100.0% |
| `pr_10_clean_constant` | 0 | 0 | 0 | 0 | 100.0% | 100.0% |
| **TOTAL** | **8** | **2** | **2** | **0** | **100.0%** | **25.0%** |

---

## Design Decisions

- **Why Human Approval?** LLMs can produce false positives or miss business context. Separating draft generation from GitHub writes (`allow_writes=False` in agents, `allow_writes=True` only in `/drafts/{id}/approve`) prevents noisy or harmful automated comments.
- **Why LangGraph?** Explicit state, conditional routing (`pull_request` vs. `issues`), bounded retries, persistent SQLite checkpointing, and native `interrupt_before=["human_approval"]` for human-in-the-loop pauses.
- **Why MCP with PyGithub Fallback?** Using GitHub's official MCP server behind a unified `GitHubTools` facade keeps tool calls standardized, while the automatic PyGithub fallback ensures reliability when Node.js/`npx` or MCP is unavailable.

---

## Limitations & Future Ideas

- **Current Limitations:** Single-process in-memory rate limiter; diff line numbers are best-effort from unified hunks rather than full AST analysis; `CONTRIBUTING.md` RAG falls back to keyword overlap if ChromaDB is not installed.
- **Future Ideas:** Redis-backed rate limiting, inline per-line PR review comments (GitHub Pull Request Review API), Alembic migration scripts for production schema evolution, and automated fine-tuning/prompt optimization from the `Feedback` table.

---

## Interview Talking Points

1. **Privilege Separation & Guardrails:** How PRPilot enforces read-only GitHub access in agents (`allow_writes=False`), redacts secrets before LLM calls, enforces action allowlists (`comment`, `label`), and defends against prompt injection in PR descriptions.
2. **Human-in-the-Loop Architecture:** Using LangGraph `interrupt_before` + SQLite checkpoints + a FastAPI/Streamlit approval queue, while capturing `edited_content` in `Feedback` to measure **approval rate** and **edit rate**.
3. **Evaluation-Driven Development:** Measuring reviewer precision, recall, and false positives on a 10-PR benchmark dataset instead of relying on vibes.
