#!/usr/bin/env bash
# Render reports/report.md to DOCX (pandoc) and PDF (pandoc HTML + headless Chrome).
set -euo pipefail
cd "$(dirname "$0")"

pandoc report.md --resource-path=.:.. -o report.docx
pandoc report.md --standalone --embed-resources --resource-path=.:.. --css style.css \
  --metadata pagetitle="Freight Rate Prediction" -o report.html

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [[ -x "$CHROME" ]]; then
  "$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$PWD/report.pdf" "file://$PWD/report.html" 2>/dev/null
  echo "wrote reports/report.docx and reports/report.pdf"
else
  echo "wrote reports/report.docx (Chrome not found, open report.html and print to PDF)"
fi
