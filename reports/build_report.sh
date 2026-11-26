#!/usr/bin/env bash
# Render report.md and its figures into an optionally separate output directory.
set -euo pipefail
report_dir="$(cd "$(dirname "$0")" && pwd)"
output_dir="${1:-$report_dir}"
mkdir -p "$output_dir"
output_dir="$(cd "$output_dir" && pwd)"
cd "$report_dir"

pandoc report.md --resource-path=.:.. -o "$output_dir/report.docx"
pandoc report.md --standalone --embed-resources --resource-path=.:.. --css style.css \
  --metadata pagetitle="Freight Rate Prediction" -o "$output_dir/report.html"

chrome_bin="${CHROME_BIN:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
if [[ -x "$chrome_bin" ]] || command -v "$chrome_bin" >/dev/null; then
  profile_dir="$(mktemp -d "${TMPDIR:-/tmp}/spotter-chrome.XXXXXXXX")"
  trap 'rm -rf -- "$profile_dir"' EXIT
  report_url="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$output_dir/report.html")"
  "$chrome_bin" --headless --disable-gpu --disable-background-networking --no-first-run \
    --host-resolver-rules='MAP * ~NOTFOUND' --user-data-dir="$profile_dir" --no-pdf-header-footer \
    --print-to-pdf="$output_dir/report.pdf" "$report_url"
  echo "Wrote DOCX and PDF in $output_dir"
else
  echo "Wrote DOCX in $output_dir. Set CHROME_BIN to render PDF." >&2
fi
