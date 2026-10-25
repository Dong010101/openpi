#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${PI_CONDA_ENV:-pi}"
INDEX_URL="${PI_PYPI_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required to create the ${ENV_NAME} environment" >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  conda env create --file "${REPO_ROOT}/environment.yml" --name "${ENV_NAME}"
fi

PYTHON="$(conda run --no-capture-output -n "${ENV_NAME}" python -c 'import sys; print(sys.executable)')"
ENV_PREFIX="$(${PYTHON} -c 'import sys; print(sys.prefix)')"
UV="$(conda run --no-capture-output -n "${ENV_NAME}" python -c 'import shutil; print(shutil.which("uv") or "")')"
if [[ -z "${UV}" ]]; then
  "${PYTHON}" -m pip install --index-url "${INDEX_URL}" "uv==0.5.14"
  UV="${ENV_PREFIX}/bin/uv"
fi

cd "${REPO_ROOT}"
export GIT_LFS_SKIP_SMUDGE=1
# Install build helpers and the source-only packages before the project. This
# avoids isolated-build downloads on machines where those packages have no
# binary wheel.
"${UV}" pip install --python "${PYTHON}" --index-url "${INDEX_URL}" \
  "hatchling>=1.25" "editables>=0.6" \
  "evdev==1.9.2" "antlr4-python3-runtime==4.9.3" "promise==2.3" \
  --no-build-isolation

# Install into the Conda interpreter. The exact π₀.₅ runtime pins live in
# pyproject.toml (JAX 0.5.3, PyTorch 2.7.1, Transformers 4.53.2).
"${UV}" pip install --python "${PYTHON}" --index-url "${INDEX_URL}" \
  --link-mode=copy --editable .

# PyTorch π₀.₅ uses these local Transformers changes. Copying into the
# environment (rather than uv's cache) keeps the patch isolated to this env.
TRANSFORMERS_DIR="$(${PYTHON} -c 'import transformers, pathlib; print(pathlib.Path(transformers.__file__).parent)')"
cp -r "${REPO_ROOT}/src/openpi/models_pytorch/transformers_replace/." "${TRANSFORMERS_DIR}/"

echo "Environment ${ENV_NAME} is ready. Activate it with: conda activate ${ENV_NAME}"
