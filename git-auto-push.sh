#!/bin/bash
set -e

cd "$(dirname "$0")"
git add -A

if ! git diff --cached --quiet; then
    git commit -m "$(date '+%Y-%m-%d %H:%M:%S')"
else
    echo "No changes to commit."
fi

echo "Pulling remote changes..."
git pull --rebase

echo "Pushing to remote..."
git push
echo "Successfully pushed to remote!"
