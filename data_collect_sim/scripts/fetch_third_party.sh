#!/usr/bin/env bash
# Fetch the third-party sources used by the hd1910 robot config at pinned commits.
#
#   data_collect_sim/scripts/fetch_third_party.sh [DEST]      # default DEST = <workspace>/third_party
#
# Nothing fetched here is committed (vendor weights are under a personal non-commercial licence,
# the official meshes are CC BY-NC-SA; <workspace>/.gitignore ignores /third_party/).
# Each repo is a shallow, blob-filtered, sparse checkout of one commit, so only the listed
# directories are downloaded (the vendor repo is ~800 MB in full).
# Re-running is idempotent: an existing checkout is moved to the pinned commit again.
# After fetching, the sha256 of the key files is checked against the list at the bottom
# (the same list is in data_collect_sim/NOTES.md, hd1910 section).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"
DEST="${1:-$WS/third_party}"
mkdir -p "$DEST"

# name | url | commit | sparse paths (space separated, git sparse-checkout non-cone patterns)
REPOS=(
  "Microduck-kissqy|https://github.com/kissqy/Microduck-kissqy.git|97170fab7b9fb6570bedac6de0569c04c3eb43bf|/README.md /README.en.md /LICENSE* /microduck-hd1910/*.md /microduck-hd1910/LICENSE* /microduck-hd1910/firmware/policies/ /microduck-hd1910/firmware/kinematics/ /microduck-hd1910/firmware/console/ /microduck-hd1910/firmware/packaging/models/ /microduck-hd1910/firmware/mediad/ /microduck-hd1910/firmware/duck-control/ /microduck-hd1910/firmware/robotd/ /microduck-hd1910/firmware/docs/ /microduck-hd1910/firmware/*.md /microduck-hd1910/training-console/training/ /microduck-hd1910/training-console/docs/ /microduck-hd1910/training-console/*.md /microduck-hd1910/training-console/pyproject.toml"
  "microduck_rl|https://github.com/pollen-robotics/microduck_rl.git|8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec|/README.md /LICENSE /pyproject.toml /uv.lock /src/ /docs/"
  "microduck|https://github.com/pollen-robotics/microduck.git|1fa84386f07884e27866411bc1ba166977bced95|/README.md /LICENSE* /duck-control/ /robotd/ /kinematics/ /mediad/ /pad-imu/ /docs/"
  # BAM as pinned by microduck_rl@8d0db74 uv.lock (branch mjlab_frictionloss); has the sts3215 (Feetech) model
  "bam|https://github.com/Rhoban/bam.git|62bd8ce12154340be97e06f7f41a0ca8f116d967|/README.md /LICENSE* /setup.py /pyproject.toml /bam/"
)

fetch() {
  local name="$1" url="$2" commit="$3" paths="$4"
  local dir="$DEST/$name"
  echo "[fetch] $name @ ${commit:0:10} -> $dir"
  if [ ! -d "$dir/.git" ]; then
    git init -q "$dir"
    git -C "$dir" remote add origin "$url"
  fi
  git -C "$dir" config core.sparseCheckout true
  # shellcheck disable=SC2086
  git -C "$dir" sparse-checkout set --no-cone $paths
  git -C "$dir" fetch -q --depth 1 --filter=blob:none origin "$commit"
  git -C "$dir" -c advice.detachedHead=false checkout -q --force "$commit"
  local got
  got="$(git -C "$dir" rev-parse HEAD)"
  [ "$got" = "$commit" ] || { echo "[fetch] $name: HEAD $got != $commit" >&2; exit 1; }
}

for r in "${REPOS[@]}"; do
  IFS='|' read -r name url commit paths <<<"$r"
  fetch "$name" "$url" "$commit" "$paths"
done

# Key files: sha256 (relative to DEST). Mismatch = wrong commit or a changed file.
SUMS="$HERE/third_party.sha256"
if [ -f "$SUMS" ]; then
  echo "[fetch] checking $(grep -c . "$SUMS") key files"
  (cd "$DEST" && sha256sum --quiet -c "$SUMS")
  echo "[fetch] ok"
fi
du -sh "$DEST"/* | sed 's/^/[fetch] /'
