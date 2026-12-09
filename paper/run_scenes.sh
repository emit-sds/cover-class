#!/usr/bin/env bash
# Overnight driver for the scene figures (1, 6, 11, 12). Conditional unmixing
# uses SpecTf (configs/paper.yaml spectf.weights) at the sim-test thresholds
# from pipeline/s02_spectf.py, so run ./run_all.sh (or at least s02) first.
#
#   ./run_scenes.sh                 # everything
#   ./run_scenes.sh FC-8            # one scene
#
# Granules (~1.9 GB each) are downloaded once from LP DAAC into the granule
# cache (configs/paper.yaml: granule_cache, default emit-frac/data/emit_granules/)
# using the Earthdata login in ~/.netrc (or $EARTHDATA_TOKEN). Every stage is
# cached under outputs/scenes/<name>/; rerunning after an interruption resumes.
# To redo a scene with a new model: rm -r outputs/scenes/<name>.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p outputs
LOG=outputs/scenes.log
exec > >(tee -a "$LOG") 2>&1
echo "=== run_scenes.sh $(date) ==="

[ -f outputs/spectf/pred_sim_test.npz ] || { echo "missing SpecTf thresholds: run python pipeline/s02_spectf.py first"; exit 1; }

python pipeline/emit_download.py --check
SCENES=("${@:-FC-35 FC-A FC-4}")
python pipeline/emit_download.py ${SCENES[@]}     # all downloads up front

for s in ${SCENES[@]}; do
  echo "--- $s $(date)"
  case $s in
    FC-35) python figure6.py ;;
    FC-4)  python pipeline/s05_scene.py FC-4 && python figure1.py && python scene_info.py FC-4 ;;
    FC-A)  python pipeline/s05_scene.py FC-A && python figure11.py && python figure12.py && python scene_info.py FC-A ;;
    FC-A-v2) python pipeline/s05_scene.py FC-A-v2 && python figure11.py --scene FC-A-v2 && python figure12.py --scene FC-A-v2 && python scene_info.py FC-A-v2 ;;
    FC-8)  python pipeline/s05_scene.py FC-8 && python figure11.py --scene FC-8 && python figure12.py --scene FC-8 && python scene_info.py FC-8 ;;
    *)     python pipeline/s05_scene.py "$s" ;;
  esac
done
echo "=== done $(date) ==="
