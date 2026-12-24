#!/usr/bin/env bash
# Publish the website: copies site/ (with its generated, gitignored data/) into a fresh single-commit gh-pages branch and
# force-pushes it. app.js, style.css and the icon get ?v=<commit> so that browsers fetch them again after each deploy.
# Run `python -m n1000.site` first if the networks changed.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[ -f site/data/index.json ] || { echo "site/data is missing: run 'python -m n1000.site' first" >&2; exit 1; }
[ -z "$(git status --porcelain -- site src docs)" ] || { echo "uncommitted changes under site/, src/ or docs/: commit them first" >&2; exit 1; }
rev=$(git rev-parse --short HEAD); remote=$(git remote get-url origin)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
rsync -a --exclude '.DS_Store' site/ "$tmp/"
perl -pi -e "s/(style\.css|app\.js|favicon\.svg)\"/\$1?v=$rev\"/g" "$tmp/index.html"
touch "$tmp/.nojekyll"
cd "$tmp"
git init -q -b gh-pages && git add -A && git commit -qm "Site build from $rev"
git push -qf "$remote" gh-pages
echo "deployed $rev ($(du -sh . | cut -f1)) to gh-pages"
