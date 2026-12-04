# Deploying the Tower Site Assistant on Streamlit Community Cloud

This folder (`Tower_Site_Workshop/`) is the repository. Streamlit Cloud runs `solution/app.py`, installs the Python packages from `solution/requirements.txt` (CPU-only PyTorch) and installs Tesseract OCR from `packages.txt`.

## Before you start

- **API key:** a GitHub account and a Gemini API key are needed. Use a **separate key for the deployment** if you can: anyone with the app link uses this key's quota, so you can delete that key after grading without affecting your own work.
- **Secrets:** the key goes **only** into Streamlit's Secrets, never into a file in the repository. `.gitignore` already excludes `.env`.

## 1. Put the code on GitHub

1. On github.com, click **New repository**, name it (e.g. `tower-site-assistant`) and create it.
2. Upload the contents of `Tower_Site_Workshop/`. Upload what's *inside* the folder, so `START_HERE.md`, `packages.txt` and `solution/` end up at the top level of the repo. Either:
   - **Browser:** on the new repo page choose **uploading an existing file**, drag in all files and folders, then **Commit changes**.
   - **Git command line** (run inside `Tower_Site_Workshop/`):
     ```
     git init
     git add .
     git commit -m "Tower Site Assistant"
     git branch -M main
     git remote add origin https://github.com/<your-user>/tower-site-assistant.git
     git push -u origin main
     ```
3. Check the repo: there must be **no `.env` file** in it, and `packages.txt` must be at the top level.

## 2. Create the app on Streamlit Cloud

1. Go to **share.streamlit.io** and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub** and fill in:
   - **Repository:** your new repo
   - **Branch:** `main`
   - **Main file path:** `solution/app.py`
3. Open **Advanced settings**:
   - **Python version:** **3.11**
   - **Secrets:**
     ```
     GOOGLE_API_KEY = "your-gemini-key"
     ```
4. Click **Deploy**.

The first build takes about 5–10 minutes (PyTorch and Tesseract install). The first page load then takes another 1–2 minutes while two small models download.

## 3. Test it

- **Ask tab:** choose the example **"T05 - A-17 meaning, procedure and history"**, press **Ask**, and check that an answer with evidence IDs and a tool trace appears.
- **Evaluation tab:** should show the saved metrics.
- **Link:** copy the app URL (`https://<name>.streamlit.app`) into your submission.

## Troubleshooting

| Problem | Fix |
|---|---|
| "GOOGLE_API_KEY not found" | Add the key under the app's **Settings → Secrets**, then **Reboot app** |
| Tesseract errors | Make sure `packages.txt` is at the repository root |
| App stops with "resource limits" / out of memory | **Reboot app** from the app menu |
| 429 / 503 errors when asking | Gemini free-tier quota is busy; wait a minute (or until the daily reset) |
| App asleep after a few days without visitors | Open the link and click "wake up"; it restarts in ~1–2 minutes |
