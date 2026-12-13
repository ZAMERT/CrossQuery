#!/usr/bin/env bash
set -eo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd -- "$workspace/../.." && pwd)
cd "$workspace"

source ~/anaconda3/etc/profile.d/conda.sh
conda activate si650
export PYTHONPATH="$project_root/src:$project_root/scripts"
export JAVA_HOME="$CONDA_PREFIX/lib/jvm"
export OPENAI_API_KEY=dummy
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

configs=(configs/dev/*.json)
if (($# > 0)); then
    configs=()
    for name in "$@"; do
        if [[ ! -f "configs/dev/$name.json" ]]; then
            printf 'Unknown dev config: %s\n' "$name" >&2
            exit 1
        fi
        configs+=("configs/dev/$name.json")
    done
fi

for cfg in "${configs[@]}"; do
    name=${cfg##*/}
    name=${name%.json}
    if [[ -f "runs/dev/$name/manifest.json" ]]; then
        printf 'Already complete: %s\n' "$name"
        continue
    fi
    printf '\nRunning %s\n' "$name"
    python -m si650_retrieval run --config "$cfg"
done

if (($# == 0)); then
    python - <<'PY'
from pathlib import Path
import summarize_runs as summary

summary.VARIANTS = Path('../../data/query_variants_v3_back.jsonl')
natural_runs = {
    'bm25_mt_natural': 'Translate + BM25',
    'dense_zh_natural': 'Direct CLIR',
    'dense_mt_natural': 'Translate + dense',
    'hybrid_natural': 'Hybrid RRF',
}
summary.ORDER.extend(natural_runs)
summary.ROLE.update(natural_runs)
summary.PAIRS.append(('dense_zh_natural', 'dense_mt_natural',
                      'RQ1: direct vs translate (dense, ZH-natural)', False))
summary.main()
PY
fi
