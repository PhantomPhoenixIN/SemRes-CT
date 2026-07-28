from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from semres_ct.data import JsonlTranslationDataset, StructuredCollator
from semres_ct.evaluation.metrics import exact_match
from semres_ct.models.multiresolution import MultiResolutionCodeTranslator
from semres_ct.utils.manifest import base_manifest, file_sha256, save_manifest

SPECIAL_TOKENS = [
    "<SRC_JAVA>",
    "<SRC_PYTHON>",
    "<SRC_CPP>",
    "<TGT_JAVA>",
    "<TGT_PYTHON>",
    "<TGT_CPP>",
]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def _atomic_torch_save(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _update_registry(project_root: Path, row: dict[str, str]) -> None:
    path = project_root / "experiments/registry.csv"
    fields = [
        "experiment_id",
        "status",
        "paper_eligible",
        "direction",
        "configuration",
        "seed",
        "config_path",
        "split_hash",
        "checkpoint",
        "predictions",
        "metrics",
        "started_at",
        "completed_at",
    ]
    existing: list[dict[str, str]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle))
    existing = [item for item in existing if item.get("experiment_id") != row["experiment_id"]]
    existing.append({field: row.get(field, "") for field in fields})
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)
    os.replace(temporary, path)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "updated_at": _now_utc()}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _move_run_dir(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    os.replace(source, target)


def _validation_loss(
    model: MultiResolutionCodeTranslator,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            structures = _to_device(batch["structures"], device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                output = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                    structures=structures,
                )
            losses.append(float(output.loss.detach().cpu()))
    return float(np.mean(losses))


def _predict(
    model: MultiResolutionCodeTranslator,
    loader: DataLoader,
    tokenizer: Any,
    device: torch.device,
    output_path: Path,
    max_target_length: int,
) -> dict[str, Any]:
    model.eval()
    rows = []
    predictions: list[str] = []
    references: list[str] = []
    per_problem_scores: dict[str, float] = {}
    for batch in loader:
        structures = _to_device(batch["structures"], device)
        generated = model.generate(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            structures=structures,
            max_new_tokens=max_target_length,
            num_beams=1,
        )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for metadata, prediction in zip(batch["metadata"], decoded, strict=True):
            score = float(prediction.strip() == metadata["target_code"].strip())
            predictions.append(prediction)
            references.append(metadata["target_code"])
            per_problem_scores[str(metadata["problem_id"])] = score
            rows.append({**metadata, "prediction": prediction})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    return {
        "count": len(rows),
        "exact_match": exact_match(predictions, references),
        "per_problem_scores": per_problem_scores,
        "functional_correctness": "Pending execution harness",
    }


def run_experiment(config_path: Path, project_root: Path, resume: bool = True) -> dict[str, Any]:
    started = time.time()
    config_path = config_path.resolve()
    project_root = project_root.resolve()
    config = _load_yaml(config_path)
    model_config = _load_yaml(project_root / config["model_config"])
    dataset_config = _load_yaml(project_root / config["dataset_config"])
    training = config["training"]
    experiment_id = str(config["experiment_id"])
    debug_only = bool(config.get("debug_only", False))
    if debug_only and config.get("paper_eligible", False):
        raise ValueError("A debug-only experiment cannot be paper eligible")
    seed = int(config["seed"])
    _seed_everything(seed)

    data_path = project_root / dataset_config.get(
        "processed_path", "data/processed/multilingual_structured.jsonl"
    )
    if not data_path.exists():
        raise FileNotFoundError(f"Prepared structured dataset is missing: {data_path}")
    split_manifest = project_root / "data/splits/problem_splits.json"
    split_digest = file_sha256(split_manifest) if split_manifest.exists() else "missing"

    if debug_only:
        debug_root = project_root / "data/debug/runs"
        run_dir = debug_root / "running" / experiment_id
        completed_dir = debug_root / "completed" / experiment_id
        failed_dir = debug_root / "failed" / experiment_id
        checkpoint_dir = debug_root / "checkpoints" / experiment_id
        prediction_path = debug_root / "predictions" / f"{experiment_id}.jsonl"
        metrics_path = debug_root / "results" / f"{experiment_id}.json"
        progress_path = debug_root / "progress" / f"{experiment_id}.json"
    else:
        run_dir = project_root / "experiments/running" / experiment_id
        completed_dir = project_root / "experiments/completed" / experiment_id
        failed_dir = project_root / "experiments/failed" / experiment_id
        checkpoint_dir = project_root / "checkpoints" / experiment_id
        prediction_path = project_root / "predictions" / f"{experiment_id}.jsonl"
        metrics_path = project_root / "results/raw" / f"{experiment_id}.json"
        progress_path = project_root / "experiments/progress" / f"{experiment_id}.json"
    manifest_path = run_dir / "manifest.json"
    if completed_dir.exists():
        if resume and metrics_path.exists():
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"Experiment already completed: {completed_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if failed_dir.exists() and resume:
        shutil.rmtree(failed_dir)

    manifest = base_manifest(experiment_id, config, project_root)
    manifest.update(
        {
            "config_path": str(config_path),
            "dataset_path": str(data_path),
            "dataset_sha256": file_sha256(data_path),
            "split_manifest_sha256": split_digest,
            "model_checkpoint": model_config["backbone"],
            "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "precision": training["precision"],
            "debug_only": debug_only,
            "result_label": "DEBUG ONLY - NOT A PAPER RESULT" if debug_only else "paper candidate",
            "output_paths": {
                "checkpoint": str(checkpoint_dir),
                "predictions": str(prediction_path),
                "metrics": str(metrics_path),
            },
        }
    )
    save_manifest(manifest_path, manifest)
    progress_base = {
        "experiment_id": experiment_id,
        "config_path": str(config_path),
        "run_dir": str(run_dir),
        "completed_dir": str(completed_dir),
        "checkpoint_last": str(checkpoint_dir / "checkpoint-last.pt"),
        "checkpoint_best": str(checkpoint_dir / "checkpoint-best.pt"),
        "prediction_path": str(prediction_path),
        "metrics_path": str(metrics_path),
        "total_epochs": int(training["epochs"]),
        "resume_requested": bool(resume),
    }
    _write_progress(progress_path, {**progress_base, "status": "running", "stage": "initializing"})
    registry_row = {
        "experiment_id": experiment_id,
        "status": "running",
        "paper_eligible": str(bool(config.get("paper_eligible", False))).lower(),
        "direction": str(config["direction"]),
        "configuration": ",".join(config.get("representations", [])) or "token_only",
        "seed": str(seed),
        "config_path": str(config_path),
        "split_hash": split_digest,
        "started_at": manifest["timestamp_utc"],
    }
    _update_registry(project_root, registry_row)

    tokenizer = AutoTokenizer.from_pretrained(model_config["backbone"], use_fast=True)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    backbone = AutoModelForSeq2SeqLM.from_pretrained(model_config["backbone"])
    backbone.resize_token_embeddings(len(tokenizer))
    if model_config.get("gradient_checkpointing", False):
        backbone.gradient_checkpointing_enable()
    if model_config.get("freeze_backbone", False):
        for parameter in backbone.parameters():
            parameter.requires_grad = False
    model = MultiResolutionCodeTranslator(
        backbone=backbone,
        hidden_size=int(model_config["hidden_size"]),
        enabled=tuple(config.get("representations", [])),
        relation_count=16,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    collator = StructuredCollator(
        tokenizer,
        max_source_length=int(training["max_source_length"]),
        max_target_length=int(training["max_target_length"]),
    )
    train_dataset = JsonlTranslationDataset(data_path, "train", config["direction"])
    validation_dataset = JsonlTranslationDataset(data_path, "validation", config["direction"])
    test_dataset = JsonlTranslationDataset(data_path, "test", config["direction"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )
    accumulation = int(training["gradient_accumulation"])
    epochs = int(training["epochs"])
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(training["learning_rate"]),
    )
    update_steps = math.ceil(len(train_loader) / accumulation) * epochs
    warmup_steps = round(update_steps * float(training["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, update_steps)
    checkpoint_path = checkpoint_dir / "checkpoint-last.pt"
    start_epoch = 0
    global_step = 0
    best_loss = float("inf")
    stale_epochs = 0
    history = []
    resumed_from_checkpoint = False
    if resume and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_loss = float(state["best_loss"])
        stale_epochs = int(state["stale_epochs"])
        history = list(state.get("history", []))
        resumed_from_checkpoint = True
    _write_progress(
        progress_path,
        {
            **progress_base,
            "status": "running",
            "stage": "training",
            "current_epoch": start_epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "stale_epochs": stale_epochs,
            "resumed_from_checkpoint": resumed_from_checkpoint,
        },
    )

    use_amp = device.type == "cuda" and training["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(start_epoch, epochs):
        _write_progress(
            progress_path,
            {
                **progress_base,
                "status": "running",
                "stage": "epoch_started",
                "current_epoch": epoch,
                "global_step": global_step,
                "best_loss": best_loss,
                "stale_epochs": stale_epochs,
                "resumed_from_checkpoint": resumed_from_checkpoint,
            },
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for batch_index, batch in enumerate(train_loader):
            structures = _to_device(batch["structures"], device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                output = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                    structures=structures,
                )
                loss = output.loss / accumulation
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu()) * accumulation
            should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
        validation_loss = _validation_loss(model, validation_loader, device, use_amp)
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / len(train_loader),
                "validation_loss": validation_loss,
            }
        )
        state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": best_loss,
            "stale_epochs": stale_epochs,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "history": history,
        }
        _atomic_torch_save(state, checkpoint_path)
        if improved:
            _atomic_torch_save(state, checkpoint_dir / "checkpoint-best.pt")
        _write_progress(
            progress_path,
            {
                **progress_base,
                "status": "running",
                "stage": "epoch_completed",
                "current_epoch": epoch,
                "global_step": global_step,
                "best_loss": best_loss,
                "stale_epochs": stale_epochs,
                "latest_train_loss": history[-1]["train_loss"],
                "latest_validation_loss": validation_loss,
                "checkpoint_written": str(checkpoint_path),
                "best_checkpoint_written": improved,
                "resumed_from_checkpoint": resumed_from_checkpoint,
            },
        )
        if stale_epochs >= int(training["early_stopping_patience"]):
            break

    _write_progress(
        progress_path,
        {
            **progress_base,
            "status": "running",
            "stage": "prediction",
            "current_epoch": min(max(start_epoch, len(history)), epochs),
            "global_step": global_step,
            "best_loss": best_loss,
            "stale_epochs": stale_epochs,
            "resumed_from_checkpoint": resumed_from_checkpoint,
        },
    )
    best_state = torch.load(checkpoint_dir / "checkpoint-best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    metrics = _predict(
        model,
        test_loader,
        tokenizer,
        device,
        prediction_path,
        int(training["max_target_length"]),
    )
    metrics.update(
        {
            "experiment_id": experiment_id,
            "direction": config["direction"],
            "phase": config.get("phase", ""),
            "ablation": config.get("ablation", ""),
            "seed": seed,
            "best_validation_loss": best_loss,
            "history": history,
            "training_seconds": time.time() - started,
            "peak_gpu_memory_bytes": (
                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
            ),
            "paper_eligible": bool(config.get("paper_eligible", False)),
        }
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest.update({"status": "completed", "metrics": metrics})
    save_manifest(manifest_path, manifest)
    completed_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(run_dir, completed_dir)
    registry_row.update(
        {
            "status": "completed",
            "checkpoint": str(checkpoint_dir / "checkpoint-best.pt"),
            "predictions": str(prediction_path),
            "metrics": str(metrics_path),
            "completed_at": manifest["timestamp_utc"],
        }
    )
    _update_registry(project_root, registry_row)
    _write_progress(
        progress_path,
        {
            **progress_base,
            "status": "completed",
            "stage": "completed",
            "global_step": global_step,
            "best_loss": best_loss,
            "stale_epochs": stale_epochs,
            "metrics": str(metrics_path),
        },
    )
    return metrics
