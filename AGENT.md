# Agent Guide

## Project overview

This repository implements a Python gRPC service that categorizes personal expenses using deterministic rules and a scikit-learn model. The service expects transaction `head`, `comment`, and `amount` fields and returns a category, confidence, and review status.

## Key files

- `main.py` starts the gRPC server and loads the model.
- `interface/grpc/servicer/expenseCategorizerServer.py` contains request handling, category rules, model inference, and low-confidence capture.
- `model_utils.py` prepares transaction text and amount features for the model.
- `proto/expenseCategorizer.proto` defines the gRPC API; generated Python stubs are in `interface/grpc/servicer/generated/`.
- `training/train_model.py` trains and saves `model/expense-pipeline.joblib`.
- `training/approve_corrections.py` supports review of pending predictions and promotion of verified corrections.
- `test/test_grpc_model.py` exercises unary and streaming categorization.

## Development and validation

- Install the pinned dependencies with `pip install -r requirements.txt` when an environment is available.
- Run the gRPC regression suite with `python test/test_grpc_model.py`.
- Regenerate Python gRPC stubs only when the `.proto` definition changes:

  ```bash
  python -m grpc_tools.protoc -Iproto \
    --python_out=interface/grpc/servicer/generated \
    --pyi_out=interface/grpc/servicer/generated \
    --grpc_python_out=interface/grpc/servicer/generated \
    proto/expenseCategorizer.proto
  ```

- Do not edit generated stubs by hand; regenerate them from the protocol definition.
- Keep changes consistent with the existing Python code style and preserve both unary and bidirectional-streaming behavior when changing categorization logic.

## Training data and artifacts

- Train with `python training/train_model.py`. The training workflow expects the categorized expense sheet at `~/Downloads/Expense Sheet - Categorized.csv`; verified corrections may be read from `data/corrections.csv`.
- Reviewing low-confidence predictions may update files under `data/`. Treat these as user data: do not replace, delete, or fabricate records as part of unrelated changes.
- Training overwrites the saved model artifact. Do not retrain unless the required source data is available and the task calls for a model update.

## Experimental LoRA training

- The optional local SLM workflow lives in `training/lora/` and is run interactively from `train_lora_slm.ipynb` (Qwen2.5 3B) or `train_lora_slm_lite.ipynb` (Qwen2.5 1.5B, tuned for lower-memory Apple Silicon). It uses `mlx-lm` and requires native Apple Silicon/macOS; it is not part of the standard service or CPU training workflow.
- The notebooks use `~/Downloads/Expense Sheet - Categorized.csv` and optionally `data/corrections.csv`, generate stratified ChatML `train.jsonl`/`valid.jsonl` data, train and evaluate LoRA adapters, and can fuse an adapter into a standalone model. Review the notebook's configured data, adapter, and output paths before running: the two notebooks use different locations.
- Treat generated datasets, adapters, and fused model files as local artifacts; check disk space and ensure source/correction data is available before running, since notebook cells install dependencies and write or overwrite artifacts.
- This remains an experimental/local SLM path; do not replace or alter the production `model/expense-pipeline.joblib` workflow unless explicitly requested. See `training/lora/LORA_TRAINING.md` and `training/lora/RAEDME.md` for background and instructions.

See `README.md` for service/container usage and `ML_ARCHITECTURE.md` for details about model features, inference, and the correction workflow.