#!/usr/bin/env bash
# Build and replay all 21 DeepInfer Split-V CuTe DSL PTX white-box Lean 4.37 modules (plus Layer-2 Sampling).
set -euo pipefail
cd "$(dirname "$0")"

SPLITV_MODS=(
  SplitVText.Kit
  SplitVText.NormChunk
  SplitVText.RadixHistD0
  SplitVText.RadixReduceD0
  SplitVText.RadixHistD1
  SplitVText.RadixReduceD1
  SplitVText.RadixHistD2
  SplitVText.RadixReduceD2
  SplitVText.RetainedChunk
  SplitVText.WriteTotalsSample
  SplitVText.DrawSample
  SplitVText.WriteTotalsVerify
  SplitVText.DrawVerify
  SplitVText.DrawSampleRaw
  SplitVPTX
  SplitVNorm
  SplitVRadix
  SplitVRetained
  SplitVContract
  SplitVDrawVerify
  SplitVEndToEnd
)

if [ -n "${LACHESIS_BUILD:-}" ] && [ -n "${THEORY_BUILD:-}" ]; then
  # Offline / prebuilt-cache verification path using existing Lachesis + theory + Mathlib builds.
  BUILD_DIR="${BUILD_DIR:-$PWD/build}"
  mkdir -p "$BUILD_DIR/SplitVText" "$BUILD_DIR/log"
  LP="$BUILD_DIR:$THEORY_BUILD:$LACHESIS_BUILD"
  if [ -n "${MATHLIB_LAKE_DIR:-}" ]; then
    LP="$LP:$MATHLIB_LAKE_DIR/build/lib/lean"
    for p in "$MATHLIB_LAKE_DIR"/packages/*/.lake/build/lib/lean; do
      [ -d "$p" ] && LP="$LP:$p"
    done
  fi
  export LEAN_PATH="$LP${LEAN_PATH:+:$LEAN_PATH}"
  for mod in "${SPLITV_MODS[@]}"; do
    rel="${mod//.//}"
    out="$BUILD_DIR/${rel}.olean"
    mkdir -p "$(dirname "$out")"
    rm -f "${out}"*
    lean -DwarningAsError=true -s 131072 -R "$PWD" -o "$out" "$PWD/${rel}.lean"
  done
  SMODS=$(find "$THEORY_BUILD" -name "*.olean" | sed "s|^$THEORY_BUILD/||; s|\.olean$||; s|/|.|g" | sort)
  leanchecker -v $SMODS "${SPLITV_MODS[@]}"
else
  args=()
  if [ -n "${LEAN_PACKAGES_JSON:-}" ]; then
    args+=("--packages=$LEAN_PACKAGES_JSON" "--no-cache")
  fi
  # lakefile.toml makes warnings errors in this bundle only; dependency linters stay warnings.
  lake "${args[@]}" build
  lake "${args[@]}" env leanchecker -v "${SPLITV_MODS[@]}"
fi
