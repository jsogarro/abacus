#!/bin/bash
set -u
B=bundle-20261123T125416Z
V=validation-$(date -u +%Y%m%dT%H%M%SZ)
O=$HOME/abacus/outputs
mkdir -p "$O/$V"
SRC=$(readlink -f "$HOME/abacus/shared/current")
IMG=abacus-gpu:504d885a2bbc-886bd720a318
echo "$V" > "$HOME/validation-run-name"
docker run -d --name abacus-val-$V --security-opt no-new-privileges --cap-drop ALL --gpus all \
  --user "$(id -u):$(id -g)" --env HOME=/tmp --env CUBLAS_WORKSPACE_CONFIG=:4096:8 --env PYTORCH_NVML_BASED_CUDA_CHECK=1 \
  --env ABACUS_CODE_COMMIT=504d885a2bbce96a02608a21696d551762ab93d2 \
  --read-only --tmpfs /tmp --network none \
  --mount type=bind,source="$SRC",target=/work,readonly \
  --mount type=bind,source="$O",target=/outputs --workdir /work "$IMG" \
  sh -c "python -m abacus_core.tuning run-validation --inputs /outputs/$B/bundle --device cuda --output /outputs/$V/selection.json > /outputs/$V/run.log 2>&1; echo \$? > /outputs/$V/exit_code"
echo "started $V"
