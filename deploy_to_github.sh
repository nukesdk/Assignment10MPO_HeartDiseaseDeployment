#!/usr/bin/env bash
# ---------------------------------------------------------------
# Push this folder to a NEW public GitHub repo, then deploy on
# Render. Requires the GitHub CLI (`gh`) authenticated to your
# account. Install: https://cli.github.com
# ---------------------------------------------------------------
set -euo pipefail

REPO_NAME="HeartDiseaseDeployment"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT_DIR"

# 1. Initialise repo (idempotent)
if [ ! -d ".git" ]; then
  git init -b main
fi

git add .
git commit -m "Heart disease prediction — Assignment 10 (Flask + Render)" || true

# 2. Create the public GitHub repo & push
if ! gh repo view "$REPO_NAME" >/dev/null 2>&1; then
  gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
else
  git remote set-url origin "https://github.com/$(gh api user --jq .login)/$REPO_NAME.git" || true
  git push -u origin main
fi

echo
echo "✅ Repo pushed: https://github.com/$(gh api user --jq .login)/$REPO_NAME"
echo
echo "Next steps — deploy on Render:"
echo "  1. Open https://render.com → New + → Web Service"
echo "  2. Connect the $REPO_NAME repo"
echo "  3. Build Command  : pip install -r requirements.txt"
echo "  4. Start Command  : gunicorn app:app --bind 0.0.0.0:\$PORT"
echo "  5. Click 'Create Web Service' and wait for the first build"
echo "  6. Copy the public URL and paste it at the top of README.md"
