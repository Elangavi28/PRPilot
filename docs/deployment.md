# Deployment & Local Webhook Testing Guide

## 1. Run Everything with Docker Compose
1. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`, `GITHUB_TOKEN`, and `GITHUB_WEBHOOK_SECRET`.
2. Start PostgreSQL, FastAPI, and Streamlit:
   ```bash
   docker compose up -d --build
   ```
3. Verify:
   - API health: `http://localhost:8000/health`
   - Approval Dashboard: `http://localhost:8501`

---

## 2. Test Webhooks Locally with ngrok
1. Start the stack (`docker compose up -d` or `uvicorn app.main:app --reload`).
2. Expose port `8000` with ngrok:
   ```bash
   ngrok http 8000
   ```
3. Copy the HTTPS forwarding URL (e.g. `https://abc123.ngrok-free.app`).
4. In your GitHub test repo → **Settings → Webhooks → Add webhook**:
   - **Payload URL:** `https://abc123.ngrok-free.app/webhook/github`
   - **Content type:** `application/json`
   - **Secret:** exact value of `GITHUB_WEBHOOK_SECRET` from `.env`
   - **Events:** select **Pull requests** and **Issues**
5. Open a test PR or Issue — it will appear as a `pending` draft in the Streamlit dashboard!

---

## 3. Deploy to AWS EC2
1. Launch an Ubuntu EC2 instance (open ports `22`, `80`, `443` in the Security Group).
2. Install Docker, Docker Compose plugin, and Nginx:
   ```bash
   sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 nginx
   ```
3. Clone the repo, create `.env`, and start the services:
   ```bash
   docker compose up -d --build
   ```
4. Copy `deploy/nginx.conf` to `/etc/nginx/sites-available/prpilot`, enable it, and reload Nginx:
   ```bash
   sudo cp deploy/nginx.conf /etc/nginx/sites-available/prpilot
   sudo ln -sf /etc/nginx/sites-available/prpilot /etc/nginx/sites-enabled/prpilot
   sudo nginx -t && sudo systemctl reload nginx
   ```
5. (Recommended) Add HTTPS with Certbot:
   ```bash
   sudo apt-get install -y certbot python3-certbot-nginx
   sudo certbot --nginx -d your-domain.example.com
   ```
6. Point your GitHub Webhook Payload URL to `https://your-domain.example.com/webhook/github`.
