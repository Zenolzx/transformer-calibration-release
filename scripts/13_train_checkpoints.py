"""Train the experiment C trajectory using only the course snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "snapshot/code"))

import torch
from lab_tools import train
from training_lab_code.checkpoint import read_checkpoint

STEPS = (100, 300, 500)


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    seed = parser.parse_args().seed
    expected_env = Path("/home/liuzhexi/.venvs/prob-stat-calibration")
    if Path(sys.prefix) != expected_env or not torch.cuda.is_available():
        raise RuntimeError("请使用本作业独立环境，并确认 CUDA 可用。")
    output = (ROOT / "results/experiment-c" if seed == 42 else
              ROOT / "results/supplement/trajectories" / f"seed-{seed}")
    model_config = ROOT / "snapshot/model/config.json"
    data = ROOT / "snapshot/data"
    run_dir = output / "training"
    checkpoints = output / "checkpoints"
    if not Path(train.__file__).resolve().is_relative_to(ROOT / "snapshot/code"):
        raise RuntimeError("训练模块未从本作业代码副本导入。")
    if not output.resolve().is_relative_to(ROOT):
        raise RuntimeError("实验 C 输出目录必须位于本作业目录。")
    config = json.loads(model_config.read_text(encoding="utf-8"))
    if config["training"]["total_steps"] != STEPS[-1]:
        raise RuntimeError("训练配置与实验 C 的500步轨迹不一致。")
    checkpoints.mkdir(parents=True, exist_ok=True)
    if seed != 42:
        config["training"]["seed"] = seed
        model_config = output / "training-config.json"
        content = json.dumps(config, indent=2) + "\n"
        if model_config.exists() and model_config.read_text(encoding="utf-8") != content:
            raise RuntimeError("已有训练配置与指定种子不一致。")
        model_config.write_text(content, encoding="utf-8")
    last = run_dir / "last.pt"
    completed = int(read_checkpoint(last)["iteration"]) if last.exists() else 0
    for step in STEPS:
        destination = checkpoints / f"step-{step:03d}.pt"
        if completed > step:
            if not destination.is_file() or read_checkpoint(destination)["iteration"] != step:
                raise RuntimeError(f"缺少第{step}步独立权重，请保留文件并检查。")
            continue
        if completed < step:
            print(f"训练至第{step}步，输出目录为 {run_dir}", flush=True)
            summary = train.run(model_config, data, run_dir, device="cuda",
                                resume=last if last.exists() else None, stop_after=step)
            if summary["step"] != step:
                raise RuntimeError(f"训练未达到第{step}步。")
            completed = step
        if read_checkpoint(last)["iteration"] != step:
            raise RuntimeError(f"last.pt 步数与第{step}步不符。")
        if destination.exists():
            if hash_file(destination) != hash_file(last):
                raise RuntimeError(f"已有第{step}步权重与本次轨迹不符。")
        else:
            temporary = destination.with_suffix(".tmp")
            shutil.copyfile(last, temporary)
            os.replace(temporary, destination)
        print(f"已保存第{step}步权重。", flush=True)
    manifest = {"steps": list(STEPS), "config_sha256": hash_file(model_config),
                "data_manifest_sha256": hash_file(data / "manifest.json"),
                "checkpoint_sha256": {str(step): hash_file(checkpoints / f"step-{step:03d}.pt")
                                      for step in STEPS}}
    (output / "checkpoint-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("步骤13完成：已保存同一条轨迹的100、300、500步权重。")


if __name__ == "__main__":
    main()
