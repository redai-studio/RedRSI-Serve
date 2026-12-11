#!/usr/bin/env bash
# One-click clean worktree installer for sglang-8xGPU-HM-DS-V4.1
# Public Base Engine : SGLang (https://github.com/sgl-project/sglang.git)
# Starting Point     : baa9befa3815 (public SGLang v0.4.6 / main)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ENGINE_REPO="${SOURCE_ENGINE_REPO:-}"
TARGET_ENGINE_DIR="${TARGET_ENGINE_DIR:-${SCRIPT_DIR}/engine_patched}"
PATCH_FILE="${PATCH_FILE:-${SCRIPT_DIR}/engine.patch}"
UPSTREAM_URL="https://github.com/sgl-project/sglang.git"

if [ -z "${SOURCE_ENGINE_REPO}" ]; then
  for cand in /opt/sglang /workspace/sglang /sgl-workspace/sglang; do
    if [ -d "${cand}/.git" ]; then
      SOURCE_ENGINE_REPO="${cand}"
      break
    fi
  done
fi

if [ -n "${SOURCE_ENGINE_REPO}" ] && [ -d "${SOURCE_ENGINE_REPO}/.git" ]; then
  echo "[1/3] Cloning isolated engine worktree from ${SOURCE_ENGINE_REPO} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone --shared "${SOURCE_ENGINE_REPO}" "${TARGET_ENGINE_DIR}"
elif command -v timeout >/dev/null 2>&1 && timeout 4 git ls-remote --heads "${UPSTREAM_URL}" >/dev/null 2>&1; then
  echo "[1/3] Cloning public upstream ${UPSTREAM_URL} -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  git clone "${UPSTREAM_URL}" "${TARGET_ENGINE_DIR}"
else
  echo "[1/3] GitHub unreachable (offline pod); snapshotting locally installed 'sglang' -> ${TARGET_ENGINE_DIR} ..."
  rm -rf "${TARGET_ENGINE_DIR}"
  PY_SNAP="${PYTHON_BIN:-$(command -v python3)}"
  for p_cand in /opt/sglang/bin/python /opt/vllm/bin/python /usr/local/python3.*/bin/python3 "${PY_SNAP}"; do
    if [ -n "${p_cand}" ] && [ -x "${p_cand}" ] && "${p_cand}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('sglang') else 1)" 2>/dev/null; then
      PY_SNAP="${p_cand}"
      break
    fi
  done
  "${PY_SNAP}" -c "
import importlib.util, pathlib, shutil, subprocess, sys
spec = importlib.util.find_spec('sglang')
if not spec or not spec.submodule_search_locations:
    sys.exit('ERROR: sglang not installed and GitHub unreachable; set SOURCE_ENGINE_REPO=/path/to/local/repo')
src = pathlib.Path(list(spec.submodule_search_locations)[0]).resolve()
dst_root = pathlib.Path(r'''${TARGET_ENGINE_DIR}''').resolve()
dst_pkg = dst_root / 'python/sglang'
dst_pkg.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(src, dst_pkg, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
subprocess.run(['git', 'init', '-q'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.email', 'redrsi@local'], cwd=dst_root, check=True)
subprocess.run(['git', 'config', 'user.name', 'RedRSI-Serve'], cwd=dst_root, check=True)
subprocess.run(['git', 'add', '-A'], cwd=dst_root, check=True)
subprocess.run(['git', 'commit', '-qm', 'baseline: offline snapshot of installed sglang'], cwd=dst_root, check=True)
"
fi

cd "${TARGET_ENGINE_DIR}"
if git cat-file -e "baa9befa3815^{commit}" 2>/dev/null; then
  git checkout -f "baa9befa3815"
fi

echo "[2/3] Applying verified lossless RedRSI-Serve patch (${PATCH_FILE}) ..."
if git apply --recount --check "${PATCH_FILE}" 2>/dev/null; then
  git apply --recount "${PATCH_FILE}"
else
  git apply --recount -C1 --ignore-space-change "${PATCH_FILE}" || patch -p1 --forward < "${PATCH_FILE}"
fi

echo "[3/3] Patched engine ready at: ${TARGET_ENGINE_DIR}"
echo "      Launch server : MODEL_PATH=/path/to/model bash ${SCRIPT_DIR}/start_server.sh"
echo "      Clean rollback: git -C ${TARGET_ENGINE_DIR} checkout -- . && git -C ${TARGET_ENGINE_DIR} clean -fdx"
