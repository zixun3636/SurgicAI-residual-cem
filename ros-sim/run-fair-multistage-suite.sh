#!/usr/bin/env bash
set -euo pipefail

# Fair 5-stage SurgicAI / SARC evaluation suite launcher.
#
# Resolves cross-model Insert step-size mismatch automatically:
#   - Stages 1-2 (Approach, Place): unified official step sizes (high_level_step_size.txt)
#   - Stage 3    (Insert)         : each method uses its OWN native trained step size
#                                   (official: 1.0mm/3.0deg; base705k/sarc_residual/sarc: 0.2mm/2.0deg)
#   - Stages 4-5 (Regrasp,Pullout): unified official step sizes (high_level_step_size.txt)
# And enables continuous angle-cliff protection (--fix-angle-cliff) by default without retraining.
#
# Usage:
#   ./ros-sim/run-fair-multistage-suite.sh natural --episodes 10
#   ./ros-sim/run-fair-multistage-suite.sh handoff --episodes 10
#   ./ros-sim/run-fair-multistage-suite.sh bias_phys --episodes 10
#   ./ros-sim/run-fair-multistage-suite.sh bias_norm --episodes 10
#   ./ros-sim/run-fair-multistage-suite.sh compound_static --episodes 10 --level anchor
#   ./ros-sim/run-fair-multistage-suite.sh compound_flip --episodes 10 --level anchor
#   ./ros-sim/run-fair-multistage-suite.sh measured --episodes 10
#   ./ros-sim/run-fair-multistage-suite.sh ablation_unified --episodes 10
#
# Optional flags (after preset name):
#   --gui                 Show 3D AMBF GUI window (default: headless xvfb)
#   --no-docker           Run directly on native Ubuntu 20.04 + ROS Noetic (auto-detected too)
#   --dry-run             Print the resolved command without running AMBF
#   --episodes N          Paired episodes per method (default: 10)
#   --seed-start S        Starting seed (default: 1000)
#   --methods M1 M2 ...   Subset of methods (default: official base705k sarc_residual sarc)
#   --level LVL           Compound level: anchor|strong5|strong65|strong8 (default: anchor)
#   --scaling MODE        Disturbance scaling: physical|normalized (default depends on preset)
#   --output-dir DIR      Custom output directory
#   -- <extra args>       Any additional flags forwarded directly to eval_multistage_cascade.py

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    sed -n '4,32p' "$0" | sed 's/^# \{0,1\}//'
}

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    usage
    exit 0
fi

PRESET="$1"
shift

RUNNER_FLAGS=()
DRY_RUN=0
EPISODES=10
SEED_START=1000
METHODS=(official base705k sarc_residual sarc)
COMPOUND_LEVEL="anchor"
SCALING_OVERRIDE=""
OUTPUT_DIR=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --gui|--no-docker)
            RUNNER_FLAGS+=("$1")
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --episodes)
            EPISODES="$2"
            shift 2
            ;;
        --seed-start)
            SEED_START="$2"
            shift 2
            ;;
        --level)
            COMPOUND_LEVEL="$2"
            shift 2
            ;;
        --scaling)
            SCALING_OVERRIDE="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --methods)
            shift
            METHODS=()
            while [ $# -gt 0 ] && [[ "$1" != --* ]]; do
                METHODS+=("$1")
                shift
            done
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

COMMON_ARGS=(
    --episodes "$EPISODES"
    --seed-start "$SEED_START"
    --methods "${METHODS[@]}"
    --fix-angle-cliff
    --stage-max-steps 500
    --insert-max-steps 434
    --approach-trans-mm 3.0
    --insert-trans-mm 5.0
    --insert-angle-deg 10.0
    --pullout-trans-mm 5.0
    --pullout-angle-deg 20.0
)

PRESET_ARGS=()
case "$PRESET" in
    natural)
        PRESET_ARGS=(
            --regime natural
            --insert-step-mode native
            --feedback-source command
        )
        ;;
    handoff)
        PRESET_ARGS=(
            --regime handoff_shift
            --insert-step-mode native
            --handoff-shift-mm 3.0
            --handoff-shift-deg 10.0
            --feedback-source command
        )
        ;;
    bias_phys)
        PRESET_ARGS=(
            --regime insert_disturbance
            --insert-step-mode native
            --insert-bias-deg 2.5
            --disturbance-scaling "${SCALING_OVERRIDE:-physical}"
            --feedback-source command
        )
        ;;
    bias_norm)
        PRESET_ARGS=(
            --regime insert_disturbance
            --insert-step-mode native
            --insert-bias-deg 2.5
            --disturbance-scaling "${SCALING_OVERRIDE:-normalized}"
            --feedback-source command
        )
        ;;
    compound_static)
        PRESET_ARGS=(
            --regime insert_disturbance
            --insert-step-mode native
            --compound-pattern combined_static
            --compound-level "$COMPOUND_LEVEL"
            --disturbance-scaling "${SCALING_OVERRIDE:-physical}"
            --feedback-source command
        )
        ;;
    compound_flip)
        PRESET_ARGS=(
            --regime insert_disturbance
            --insert-step-mode native
            --compound-pattern combined_flip
            --compound-level "$COMPOUND_LEVEL"
            --disturbance-scaling "${SCALING_OVERRIDE:-physical}"
            --feedback-source command
        )
        ;;
    measured)
        PRESET_ARGS=(
            --regime natural
            --insert-step-mode native
            --feedback-source measured
        )
        ;;
    ablation_unified)
        PRESET_ARGS=(
            --regime natural
            --insert-step-mode unified
            --feedback-source command
        )
        ;;
    *)
        echo "ERROR: Unknown preset '$PRESET'" >&2
        echo "" >&2
        usage >&2
        exit 2
        ;;
esac

CMD=("${SCRIPT_DIR}/run-multistage-eval.sh" "${RUNNER_FLAGS[@]}" "${COMMON_ARGS[@]}" "${PRESET_ARGS[@]}")
if [ -n "$OUTPUT_DIR" ]; then
    CMD+=(--output-dir "$OUTPUT_DIR")
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
    CMD+=("${EXTRA_ARGS[@]}")
fi

if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] '
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
