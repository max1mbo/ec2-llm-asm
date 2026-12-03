#!/usr/bin/env bash
# ============================================================================
# ec2/parity.sh — the fork's invariant: with AMX off, the Linux engine is
# bit-identical to upstream
#
# Builds REF (default: upstream/main) in a temporary worktree and the working
# tree, runs the same prompts on both (greedy, --dump-all-logits, several
# thread counts, batched and --no-batch) and compares the logits of every
# prompt position byte for byte, and the generated tokens. The working tree
# runs with every non-bit-identical path switched off (--no-amx and
# --no-amx-attn, when its --help lists them). Run it after every upstream
# merge and before every push.
#
#   ec2/parity.sh
#   REF=19bc9db THREADS="1 4" ec2/parity.sh
#
# Exit 0 = identical everywhere, 1 = a difference, 2 = setup error.
# ============================================================================
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${MODEL:-$ROOT/models/qwen3-0.6b-q8_0.asmbin}"
REF="${REF:-upstream/main}"
THREADS="${THREADS:-1 2 8}"
NGEN="${NGEN:-16}"
TMP="$(mktemp -d)"
REFTREE="$TMP/ref"
cleanup() {
    git -C "$ROOT" worktree remove --force "$REFTREE" >/dev/null 2>&1
    rm -rf "$TMP"
}
trap cleanup EXIT

[[ -f "$MODEL" ]] || { echo "error: model not found: $MODEL" >&2; exit 2; }
git -C "$ROOT" rev-parse --verify -q "$REF^{commit}" >/dev/null \
    || { echo "error: unknown REF $REF (git fetch upstream?)" >&2; exit 2; }

echo "reference: $REF = $(git -C "$ROOT" log -1 --format='%h %s' "$REF")"
git -C "$ROOT" worktree add -q --detach "$REFTREE" "$REF" || exit 2
make -C "$REFTREE" -j8 inference >"$TMP/ref-build.log" 2>&1 \
    || { echo "error: REF build failed ($TMP/ref-build.log)" >&2; tail "$TMP/ref-build.log"; exit 2; }
make -C "$ROOT" -j8 inference >"$TMP/wt-build.log" 2>&1 \
    || { echo "error: working tree build failed" >&2; tail "$TMP/wt-build.log"; exit 2; }
REF_BIN="$REFTREE/build/asm-llm"
WT_BIN="$ROOT/build/asm-llm"

WT_OFF=()
help="$("$WT_BIN" --help 2>&1)"
for f in --no-amx --no-amx-attn; do
    grep -q -- "$f " <<<"$help" && WT_OFF+=("$f")
done
echo "working tree: $(git -C "$ROOT" log -1 --format='%h %s')${WT_OFF[*]:+ (with ${WT_OFF[*]})}"

# Short, a ~300-token one (several batched chunks with --no-batch as the
# cross-check), and one that crosses a 128-token chunk boundary mid-word.
LONG="$(printf 'The quick brown fox jumps over the lazy dog. %.0s' $(seq 1 30))Summarize."
PROMPTS=(
    "What is the capital of France?"
    "$LONG"
    "$(printf 'Count: %s. ' $(seq 1 60))What comes next?"
)

fail=0
run() {  # bin out extra...
    local bin="$1" out="$2"; shift 2
    "$bin" -m "$MODEL" -n "$NGEN" --print-tokens --dump-all-logits "$out.logits" "$@" \
        >"$out.stdout" 2>"$out.stderr"
    grep -a '^GEN_TOKENS' "$out.stderr" >"$out.gen"
}
for pi in "${!PROMPTS[@]}"; do
    for t in $THREADS; do
        for mode in batch nobatch; do
            extra=(-p "${PROMPTS[$pi]}" -t "$t")
            [[ $mode == nobatch ]] && extra+=(--no-batch)
            run "$REF_BIN" "$TMP/r" "${extra[@]}"
            run "$WT_BIN" "$TMP/w" "${extra[@]}" "${WT_OFF[@]}"
            tag="prompt $pi, -t $t, $mode"
            if [[ ! -s "$TMP/r.logits" ]]; then
                echo "FAIL $tag: reference wrote no logits"; fail=1
            elif cmp -s "$TMP/r.logits" "$TMP/w.logits" && cmp -s "$TMP/r.gen" "$TMP/w.gen"; then
                echo "PASS $tag ($(($(stat -c %s "$TMP/r.logits") / 4)) logits)"
            else
                echo "FAIL $tag: $(cmp "$TMP/r.logits" "$TMP/w.logits" 2>&1 | head -1)"
                diff <(cat "$TMP/r.gen") <(cat "$TMP/w.gen") | head -4
                fail=1
            fi
        done
    done
done
[[ $fail == 0 ]] && echo "RESULT: bit-identical to $REF" || echo "RESULT: DIFFERENT from $REF"
exit $fail
