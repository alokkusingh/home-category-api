# Agent Guide

## Scope
- This is a Python gRPC expense-category/classification API. `main.py` starts the server with health checking and reflection; dependencies are pinned in `requirements.txt`.
- The gRPC contract is defined by `proto/expenseCategorizer.proto`; generated Python modules live under `interface/grpc/servicer/generated`.

## Development
- Create an isolated Python environment and install dependencies with `pip install -r requirements.txt`.
- Regenerate the gRPC code using the command in `README.md` whenever the `.proto` contract changes; keep generated code and server implementation in sync.
- Start locally with `python main.py`; the service listens on port `50051`. Use `grpcurl` as documented for a manual smoke check.
- No automated test command is configured in the inspected project. Add focused tests for behavior changes; do not use personal financial data in fixtures or logs.