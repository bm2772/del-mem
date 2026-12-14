#!/usr/bin/env bash
# Rebuild docs/REPORT.pdf from docs/REPORT.md (needs pandoc + Google Chrome).
cd "$(dirname "$0")"; T=$(mktemp -d)
pandoc REPORT.md -f markdown+lists_without_preceding_blankline -s --metadata pagetitle="IterRet with δ-mem report" --css report.css --embed-resources -o "$T/report.html"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD/REPORT.pdf" "file://$T/report.html"
