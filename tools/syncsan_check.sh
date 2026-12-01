#!/usr/bin/env bash
# Check MegaBake's generated megakernels for data races under the PTX memory model with syncsan
# (https://github.com/ShreshthRajan/syncsan), an NVBit tool that reports every pair of conflicting accesses no
# barrier, release/acquire or async-copy wait puts in order. It runs the SM90 attention tests (the split-context
# statistics exchange: fence_acq_rel_gpu + atomic_add release, atomic_cas acquire + fence_acq_rel_gpu) and the
# static-cache decode tests under syncsan, checking only the megakernel (not PyTorch's reference kernels).
#
#     bash tools/syncsan_check.sh                         # the default tests
#     bash tools/syncsan_check.sh tests/gpu/test_task29_transformer_block.py
#     ADVERSARIAL=1 bash tools/syncsan_check.sh           # also rerun with racy loads handed stale values
#
# Needs an SM90 GPU, the CUDA 13.0 toolkit (nvcc) and cmake >= 3.29 for syncsan's one-time build (~2 min), and the
# .venv from `uv sync --extra dev --extra cuda`. Exit status: 1 when syncsan reported a race, else pytest's own.
# Expect the tests to run 20-100x slower than natively: every global and shared access of the kernel is checked.
#
# Knobs:
#     SYNCSAN_SRC=path        install syncsan from a local checkout instead of GitHub
#     SYNCSAN_KERNEL=name     kernels to check (substring of the name; default megabake_kernel)
#     ADVERSARIAL=1           second pass with SYNCSAN_ADVERSARIAL=1: the tests' exact comparisons
#                             (assert_close(..., atol=0)) then fail if a race can change the result
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || { echo "no $PY: run uv sync --locked --extra dev --extra cuda first" >&2; exit 2; }
if [ "$#" -gt 0 ]; then TESTS=("$@"); else TESTS=(tests/gpu/test_task26_attention.py tests/gpu/test_static_cache_decode.py); fi
KERNEL="${SYNCSAN_KERNEL:-megabake_kernel}"
OUT="artifacts/syncsan_$(date +%Y-%m-%d_%H%M%S)"
mkdir -p "$OUT"

cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
[ "$cap" = "9.0" ] || echo "WARNING: compute capability $cap; the attention tests skip themselves off SM90." >&2

if ! "$PY" -c "import syncsan" 2>/dev/null; then
  SPEC="${SYNCSAN_SRC:-git+https://github.com/ShreshthRajan/syncsan.git}"
  if command -v uv >/dev/null; then uv pip install --python "$PY" "$SPEC"; else "$PY" -m pip install "$SPEC"; fi
fi
SYNCSAN="$(dirname "$PY")/syncsan"
[ -f "$("$SYNCSAN" where)" ] || "$SYNCSAN" build --arch 90 > "$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; exit 2; }

# The kernel's stall watchdog (default 2 s per wait) would fire under syncsan's slowdown; keep its code path, raise the
# timeout. The plan cache is off so every test compiles and launches its own kernel.
export MEGABAKE_STALL_TIMEOUT_S="${MEGABAKE_STALL_TIMEOUT_S:-600}"

check() {   # name, extra env...
  local name=$1; shift
  echo "==> syncsan ($name): ${TESTS[*]}"
  # test_task26_repeated_mixed_body_resident_bindings counts CUDA events with torch.profiler, which sees none while
  # NVBit instruments the process (CUPTI and NVBit don't combine), so it is left out
  env "$@" "$SYNCSAN" run --exitcode 1 --kernel "$KERNEL" -- "$PY" -m pytest -q -p no:cacheprovider \
    --deselect tests/gpu/test_task26_attention.py::test_task26_repeated_mixed_body_resident_bindings "${TESTS[@]}" \
    > "$OUT/$name.log" 2>&1
  local rc=$?
  local pairs; pairs=$(grep -c "syncsan: RACE" "$OUT/$name.log")
  grep -q "instrumented launch" "$OUT/$name.log" || echo "WARNING: syncsan checked no launch of a kernel named *$KERNEL*" >&2
  echo "    exit $rc, racing pairs $pairs, $(grep -E '[0-9]+ (passed|failed)' "$OUT/$name.log" | tail -1)"
  [ "$pairs" -gt 0 ] && grep -A4 "syncsan: RACE" "$OUT/$name.log" | head -40
  return $rc
}

check report; rc=$?
if [ "${ADVERSARIAL:-0}" = 1 ]; then check adversarial SYNCSAN_ADVERSARIAL=1 || rc=$?; fi
echo "logs in $OUT"
exit $rc
