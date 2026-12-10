#!/usr/bin/env bash
set -euo pipefail

task_root="/mnt/d/概率统计大作业"
task_env="/home/liuzhexi/.venvs/prob-stat-calibration"
task_original_python="/home/liuzhexi/Lab/CS336-assignment1/.venv/bin/python"
task_uv="/home/liuzhexi/.local/bin/uv"

export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$task_root/configs" "$task_root/results/environment"
test -x "$task_uv"
test -x "$task_original_python"
test -f "$task_root/snapshot/code/transformer_lab_code/model.py"

echo "[1/4] 记录原环境中的模型依赖版本（只读）"
"$task_original_python" - <<'PY' > "$task_root/configs/requirements-model.txt"
from importlib.metadata import version
for name in ("torch", "numpy", "regex", "einops", "jaxtyping", "tqdm"):
    print(f"{name}=={version(name)}")
PY

echo "[2/4] 创建本实验专用环境"
if [ ! -x "$task_env/bin/python" ]; then
    if [ -e "$task_env" ]; then
        echo "环境目录存在但不完整，请保留输出并反馈，不要删除其他环境。"
        exit 1
    fi
    task_base_python="$("$task_original_python" -c 'import sys; print(sys._base_executable)')"
    "$task_uv" venv --python "$task_base_python" "$task_env"
fi

echo "[3/4] 安装模型依赖及统计绘图库（目标仅为新环境）"
"$task_uv" pip install --python "$task_env/bin/python" \
    --torch-backend cu130 \
    --requirements "$task_root/configs/requirements-model.txt" \
    scipy matplotlib

"$task_uv" pip freeze --python "$task_env/bin/python" \
    > "$task_root/configs/requirements-environment.txt"

echo "[4/4] 检查隔离路径、CUDA运算和模型副本导入"
"$task_env/bin/python" - <<'PY'
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys

import torch

root = Path('/mnt/d/概率统计大作业')
expected_env = Path('/home/liuzhexi/.venvs/prob-stat-calibration')
assert Path(sys.prefix) == expected_env, (sys.prefix, expected_env)
sys.path.insert(0, str(root / 'snapshot/code'))
from transformer_lab_code.model import TransformerLM

model_source = Path(inspect.getfile(TransformerLM)).resolve()
assert model_source.is_relative_to((root / 'snapshot/code').resolve())
assert torch.cuda.is_available(), '新环境未识别到CUDA，请保留输出并反馈。'
x = torch.tensor([1.0, 2.0], device='cuda')
assert (x * 2).sum().item() == 6.0
torch.cuda.synchronize()

info = {
    'python_executable': sys.executable,
    'python_version': sys.version,
    'environment': sys.prefix,
    'torch': torch.__version__,
    'cuda_runtime': torch.version.cuda,
    'cuda_available': torch.cuda.is_available(),
    'gpu': torch.cuda.get_device_name(0),
    'model_source': str(model_source),
    'packages': {name: importlib.metadata.version(name)
                 for name in ('numpy', 'regex', 'scipy', 'matplotlib')},
}
(root / 'results/environment/environment.json').write_text(
    json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
)
print(json.dumps(info, ensure_ascii=False, indent=2))
print('步骤2完成：独立环境、CUDA运算和模型副本导入检查通过。')
PY
