#!/bin/bash
# Round 4 of the learned attention weighting on L0_vis: sensor reliability per patch, given to the policy.
# Each run is P9 (`fusion_kp`, seed 42) with one change; P9's existing results are the comparison.
#
#   tag                        id    weights supervised per patch   policy gets the 6 x 6 weight map
#   fusion_kp_patchsup_map     P13   yes                            yes
#   fusion_kp_patchsup         P14   yes                            no
#   fusion_kp_map              P15   no                             yes
#
#   bash fusion/attention/run_round4.sh       (settings: GPUS, PER_GPU, SEEDS, ONLY, SEG_CKPT, EGL_OF, DRY=1)
#
# Results go to results/hard_scenario/fusion_vis/L0_vis_rgbdt_700demos_<tag>/, and a per-scene comparison with the
# plain policy, P9 and cue gating to results/hard_scenario/fusion_vis/round4_compare/
# (fusion/attention/helpers/compare_scenes.py).
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
GPUS=(${GPUS:-0 1 2})
PER_GPU=${PER_GPU:-1}
SEEDS=(${SEEDS:-42})
SEG_CKPT=${SEG_CKPT:-data/fusion_vis/runs/mix_ws/best.pt}
EGL_OF=(${EGL_OF:-})
DRY=${DRY:-0}
LEVEL=L0_vis; NDEMOS=700; VARIANT=rgbdt
export GROUP=fusion_vis TRAIN=scripts/train_fusion_policy.sh EVAL_EXTRA=--save_w \
    TEST_SETS="j_cells11 k_cells11_heldout" NTEST=55 NEVAL=660 TOPK=0
mkdir -p data/runs

PRE="policy.obs_encoder.pretrained=$SEG_CKPT"
KP="policy.obs_encoder.readout=[avg,mask,centroid,area,max,gates,keypoint,ssm]"
MAP="policy.obs_encoder.readout=[avg,mask,centroid,area,max,gates,gatemap,keypoint,ssm]"
SUP="policy.obs_encoder.patch_sup=true policy.patch_sup_weight=0.5"
# tag | hydra overrides (no spaces inside one override)
EXPERIMENTS=(
  "fusion_kp_patchsup_map|$PRE $SUP $MAP"                                                 # P13
  "fusion_kp_patchsup|$PRE $SUP $KP"                                                      # P14
  "fusion_kp_map|$PRE $MAP"                                                               # P15
)

jobs=()
for e in "${EXPERIMENTS[@]}"; do
  IFS="|" read -r tag extra <<< "$e"
  [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $tag "* ]] || continue
  for seed in "${SEEDS[@]}"; do jobs+=("$tag|$seed|$extra"); done
done
[ ${#jobs[@]} -gt 0 ] || { echo "nothing to run for ONLY=${ONLY:-}"; exit 1; }
[ "$DRY" = 1 ] || [ -f "$SEG_CKPT" ] || { echo "no $SEG_CKPT (fusion/attention/run_l0_vis.sh, stage seg)"; exit 1; }

run_one() {
  local gpu=$1 tag=$2 seed=$3 extra=$4
  local t=$tag; [ "$seed" = 42 ] || t=${tag}_seed$seed
  [ ${#EGL_OF[@]} = 0 ] || export MUJOCO_EGL_DEVICE_ID=${EGL_OF[$gpu]}
  local cmd="GPU=$gpu TAG=$t EXTRA=\"training.seed=$seed task.env_runner.test_set=j_cells11 $extra\" bash scripts/run_experiment.sh $LEVEL $VARIANT $NDEMOS"
  if [ "$DRY" = 1 ]; then echo "$cmd"; return; fi
  echo "[$(date +%H:%M)] start ${LEVEL}_${VARIANT}_${NDEMOS}demos_$t on GPU $gpu"
  eval "$cmd" || echo "!!! FAILED: ${LEVEL}_${VARIANT}_${NDEMOS}demos_$t"
}

nq=$(( ${#GPUS[@]} * PER_GPU ))
echo "$(date): ${#jobs[@]} runs on GPUs ${GPUS[*]} ($PER_GPU per GPU):"
for j in "${!jobs[@]}"; do echo "  queue $(( j % nq )): ${jobs[$j]%%|*} seed $(echo "${jobs[$j]}" | cut -d'|' -f2)"; done
for q in $(seq 0 $((nq - 1))); do
  gpu=${GPUS[$(( q % ${#GPUS[@]} ))]}
  (
    for j in "${!jobs[@]}"; do
      [ $(( j % nq )) = $q ] || continue
      IFS="|" read -r tag seed extra <<< "${jobs[$j]}"
      run_one "$gpu" "$tag" "$seed" "$extra"
    done
  ) > data/runs/round4_queue_${gpu}_$q.log 2>&1 &
done
wait
[ "$DRY" = 1 ] && { cat data/runs/round4_queue_*.log; exit 0; }
echo "$(date): all queues done"
grep -h "FAILED" data/runs/round4_queue_*.log || echo "no failed runs"
# per-scene comparison of the round-4 runs with the plain policy, P9 and cue gating
R=results/hard_scenario
CMP=(--run "Plain DP=$R/grid_bench/L0_vis_rgbdt_700demos_imagenet"
     --run "P9=$R/fusion_vis/L0_vis_rgbdt_700demos_fusion_kp"
     --run "Cue gating=$R/cue_gate/L0_vis_rgbdt_700demos_hcg_full")
for e in "${EXPERIMENTS[@]}"; do
  tag=${e%%|*}; CMP+=(--run "$tag=$R/$GROUP/${LEVEL}_${VARIANT}_${NDEMOS}demos_$tag")
done
python fusion/attention/helpers/compare_scenes.py --out $R/$GROUP/round4_compare --reference P9 "${CMP[@]}"
