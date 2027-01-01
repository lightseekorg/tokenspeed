#!/usr/bin/env bash
# Build and replay all 73 DeepInfer CuTe DSL PTX white-box Lean 4.37 modules.
set -euo pipefail
cd "$(dirname "$0")"

ALL_MODS=$(
  find proof -name "*.lean" ! -name "Inspect.lean" ! -name "ScanInspect.lean" \
    | sed 's|^proof/||; s|\.lean$||; s|/|.|g' \
    | sort
)

if [ -n "${LACHESIS_BUILD:-}" ]; then
  # Offline / prebuilt-cache verification path using an existing Lachesis + Mathlib build.
  BUILD_DIR="${BUILD_DIR:-$PWD/build}"
  mkdir -p "$BUILD_DIR" "$BUILD_DIR/log"
  LP="$BUILD_DIR:$LACHESIS_BUILD"
  if [ -n "${MATHLIB_LAKE_DIR:-}" ]; then
    LP="$LP:$MATHLIB_LAKE_DIR/build/lib/lean"
    for p in "$MATHLIB_LAKE_DIR"/packages/*/.lake/build/lib/lean; do
      [ -d "$p" ] && LP="$LP:$p"
    done
  fi
  export LEAN_PATH="$LP${LEAN_PATH:+:$LEAN_PATH}"
  # Build any missing modules in topological dependency order, then replay all 73.
  TOPO_MODS=$(python3 -c '
import pathlib, re
root = pathlib.Path("proof")
mods = {}
for p in sorted(root.rglob("*.lean")):
    if p.name in ("Inspect.lean", "ScanInspect.lean"):
        continue
    name = ".".join(p.relative_to(root).with_suffix("").parts)
    mods[name] = re.findall(r"^import\s+([A-Za-z0-9_.]+)", p.read_text(), re.M)
visited, order = set(), []
def dfs(m):
    if m in visited or m not in mods:
        return
    visited.add(m)
    for dep in mods[m]:
        dfs(dep)
    order.append(m)
for m in sorted(mods):
    dfs(m)
print("\n".join(order))
')
  for mod in $TOPO_MODS; do
    rel="${mod//.//}"
    out="$BUILD_DIR/${rel}.olean"
    if [ ! -f "$out" ] && [ ! -f "$LACHESIS_BUILD/${rel}.olean" ]; then
      mkdir -p "$(dirname "$out")"
      rm -f "${out}"*
      lean -DwarningAsError=true -s 131072 -R "$PWD/proof" -o "$out" "$PWD/proof/${rel}.lean"
    fi
  done
  leanchecker -v $ALL_MODS
else
  args=()
  if [ -n "${LEAN_PACKAGES_JSON:-}" ]; then
    args+=("--packages=$LEAN_PACKAGES_JSON" "--no-cache")
  fi
  # lakefile.toml makes warnings errors in this bundle only; dependency linters stay warnings.
  lake "${args[@]}" build
  lake "${args[@]}" env leanchecker -v $ALL_MODS
fi
