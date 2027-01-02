#!/usr/bin/env bash
# Build and replay all 9 DeepInfer Triton PTX white-box Lean 4.37 modules (plus Layer-2 Sampling).
set -euo pipefail
cd "$(dirname "$0")"

TRITON_MODS=(
  TritonCommon
  TritonDrawPhilox
  TritonDrawGrouped
  TritonDrawPairing
  TritonMath
  TritonTransformLSE
  TritonTransformQuantile
  TritonTransformCutoff
  TritonEndToEnd
)

if [ -n "${LACHESIS_BUILD:-}" ] && [ -n "${THEORY_BUILD:-}" ]; then
  # Offline / prebuilt-cache verification path using existing Lachesis + theory + Mathlib builds.
  BUILD_DIR="${BUILD_DIR:-$PWD/build}"
  mkdir -p "$BUILD_DIR" "$BUILD_DIR/log"
  LP="$BUILD_DIR:$THEORY_BUILD:$LACHESIS_BUILD"
  if [ -n "${MATHLIB_LAKE_DIR:-}" ]; then
    LP="$LP:$MATHLIB_LAKE_DIR/build/lib/lean"
    for p in "$MATHLIB_LAKE_DIR"/packages/*/.lake/build/lib/lean; do
      [ -d "$p" ] && LP="$LP:$p"
    done
  fi
  export LEAN_PATH="$LP${LEAN_PATH:+:$LEAN_PATH}"
  for mod in "${TRITON_MODS[@]}"; do
    out="$BUILD_DIR/${mod}.olean"
    rm -f "${out}"*
    lean -DwarningAsError=true -s 131072 -R "$PWD/lean" -o "$out" "$PWD/lean/${mod}.lean"
  done
  SMODS=$(find "$THEORY_BUILD" -name "*.olean" | sed "s|^$THEORY_BUILD/||; s|\.olean$||; s|/|.|g" | sort)
  leanchecker -v $SMODS "${TRITON_MODS[@]}"
else
  args=()
  if [ -n "${LEAN_PACKAGES_JSON:-}" ]; then
    args+=("--packages=$LEAN_PACKAGES_JSON" "--no-cache")
  fi
  # lakefile.toml makes warnings errors in this bundle only; dependency linters stay warnings.
  lake "${args[@]}" build
  # Replay the Layer-2 Sampling modules too, as the offline path does; build the ones the bundle does not import.
  lake "${args[@]}" build +Sampling
  SMODS=$(cd ../../theory && find Sampling -name "*.lean" | sed 's|\.lean$||; s|/|.|g' | sort)
  lake "${args[@]}" env leanchecker -v Sampling $SMODS "${TRITON_MODS[@]}"
fi
