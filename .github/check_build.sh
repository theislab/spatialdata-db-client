#!/usr/bin/env bash
# Checks the built dist/ before it is uploaded: twine metadata check, Metadata-Version 2.4, the built version equals the
# tag, and for a final release (vX.Y.Z) the install pin ALPHA_TAG in tests/test_docs_quickstart.py equals the tag.
set -euo pipefail
tag="$1"
uvx twine check --strict dist/*
meta=$(unzip -p dist/*.whl '*.dist-info/METADATA')
grep -qx 'Metadata-Version: 2.4' <<<"$meta" || { echo "wheel metadata is not Metadata-Version 2.4"; exit 1; }
built=$(sed -n 's/^Version: //p' <<<"$meta")
[[ "$built" == "${tag#v}" ]] || { echo "built version $built is not the tag $tag"; exit 1; }
if [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  grep -q "^ALPHA_TAG = \"$tag\"" tests/test_docs_quickstart.py ||
    { echo "ALPHA_TAG in tests/test_docs_quickstart.py is not $tag: move the install pins first"; exit 1; }
fi
echo "build checks passed for $tag ($built)"
