#!/bin/bash
# Usage: bash upload.sh
# This script initializes git and pushes the repo to GitHub.
# Before running: create an empty repository on GitHub named 'edge-optimized-inference'
# and have `git` and appropriate credentials (SSH key or HTTPS token) configured locally.

REPO_USER="Rinshn"
REPO_NAME="edge-optimized-inference"
REMOTE_URL="https://github.com/${REPO_USER}/${REPO_NAME}.git"

git init
git add .
git commit -m "Initial commit: Edge-optimized inference system with extensions"
git branch -M main
git remote add origin ${REMOTE_URL}
echo "Ready to push. Run: git push -u origin main"
# If using HTTPS and a token, user can run:
# git push https://${GITHUB_TOKEN}@github.com/${REPO_USER}/${REPO_NAME}.git main
