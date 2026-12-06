# home-category-api
Home Stack Classification API using ML model

## Build gRPC Stubs
```bash
python -m grpc_tools.protoc -Iproto --python_out=interface/grpc/servicer/generated --pyi_out=interface/grpc/servicer/generated --grpc_python_out=interface/grpc/servicer/generated proto/expenseCategorizer.proto
```

## Train Model
```bash
python train_model.py
```

## Run Locally
```bash
# 1. Update ~/Downloads/Expense Sheet - Categorized.csv (or append to corrections.csv)
# 2. Run training and overwrite model/expense-pipeline.joblib
python train_model.py
```

## Run the FastAPI service for LiteLLM
The REST service loads the same model and categorization rules as the gRPC service. The OpenAI-compatible chat endpoint expects the latest user message to contain a JSON transaction with `head`, `comment`, and `amount` fields. For direct requests to `/v1`, you can also provide those fields at the request root or in a `transaction` object. If a client wraps transaction data in another JSON field, the API searches unrecognized fields for an object containing `head`. The assistant message content is JSON containing `category`, `confidence`, and `needs_review`.

```bash
uvicorn openai_compatible_api:app --host 0.0.0.0 --port 8000
```

Set `MODEL_PATH` if the model artifact is stored somewhere other than `model/expense-pipeline.joblib`. Example request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"expense-classifier","messages":[{"role":"user","content":"{\"head\":\"Chicken\",\"comment\":\"\",\"amount\":450}"}]}'
```

The canonical endpoint is `/v1/chat/completions`; `/chat/completions` is also supported. A `POST /v1` compatibility alias is included for clients that send the request to their configured API base directly, but configure LiteLLM to use the canonical chat-completions endpoint where possible. The `/v1` alias accepts legacy completion requests with a `prompt` or Responses-style `input` containing the JSON transaction; its result is returned in `choices[0].text`. It also accepts LiteLLM's nested `params.prompt` format, including a single-item prompt array; when wrapped prompt text contains multiple JSON transaction objects, the last transaction object is used. If there is no embedded transaction object, the parser extracts the latest user message from a serialized chat request and supports labeled transaction text such as `Head: ... | Comment: ... | Amount: ...`. Otherwise, plain text is treated as an expense description and categorized, not answered as a general LLM prompt. Completion-style `/v1` responses expose the result both as `choices[0].text` and in LiteLLM custom-provider format at `data[0].output[0]`. For direct transaction requests, provide a `transaction` object or `head`, `comment`, and `amount` at the request root. Model listing is available at `/v1/models` and `/models`. Example LiteLLM proxy model configuration:

```yaml
model_list:
  - model_name: expense-classifier
    litellm_params:
      model: openai/expense-classifier
      api_base: http://expense-api:8000/v1
      api_key: dummy
```

You can also set `api_base` to `http://expense-api:8000` without the `/v1` suffix. Requests with `stream: true` receive OpenAI-compatible Server-Sent Events, ending with `data: [DONE]`. Because this is a classifier rather than a text-generation model, it predicts once and sends the complete JSON classification in a single content chunk rather than generating incremental tokens. Prompt-style requests to `/v1` use completion chunks; chat requests use chat-completion chunks.

## Build Container
```bash
# Build and Publish
docker build -t alokkusingh/home-category-api:latest -t alokkusingh/home-category-api:1.0.0 .
docker push alokkusingh/home-category-api:latest
docker push alokkusingh/home-category-api:1.0.0
```
### Run Locally
```bash
docker run -p 50051:50051 --rm --name home-category-api alokkusingh/home-category-api
```

```bash
pip install neptune
```
```bash
pip install neptune-notebooks
jupyter nbextension enable --py neptune-notebooks
```

## Test Locally
```bash
# Install gRPC CURL Client
brew install grpcurl
```
```bash
grpcurl --plaintext localhost:50051 list
```
```bash
grpcurl -plaintext localhost:50051 describe
```
```bash
grpcurl -plaintext localhost:50051 describe interface.grpc.servicer.ExpenseCategorizer
```
```bash
grpcurl -plaintext localhost:5051 describe grpc.health.v1.Health
```
```bash
grpcurl -plaintext localhost:50051 grpc.health.v1.Health/Check
```
```bash
# Expected - Grocery
grpcurl -plaintext -d '{"head": "Chicken"}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Education
grpcurl -plaintext -d '{"head": "Drawing class", "comment": "Something", "amount": 500}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Celebration
grpcurl -plaintext -d '{"head": "birthday", "comment": "", "amount": 34000}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
grpcurl -plaintext -d '{"head": "fitness", "comment": "", "amount": 1090500}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Education
grpcurl -plaintext -d '{"head": "Stationary", "comment": "", "amount": 100}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Medical
grpcurl -plaintext -d '{"head": "Physiotherepist", "comment": "", "amount": 100}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Travel
grpcurl -plaintext -d '{"head": "Auto", "comment": "", "amount": 100}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Grocery
grpcurl -plaintext -d '{"head": "Dishwasher", "comment": "", "amount": 459}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Grocery
grpcurl -plaintext -d '{"head": "Dishwasher", "comment": "Rs 2556.00 at FLIPKART PAYMENTS on 10-10-2024 19%3A39%3A23,2556.0", "amount": 2556}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Appliances
grpcurl -plaintext -d '{"head": "Dishwasher", "comment": "INR 32472 at Flipkart In on 10-10-2024 17%3A59%3A32", "amount": 32472}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```
```bash
# Expected - Fitness
grpcurl -plaintext -d '{"head": "Protein Powder", "comment": "", "amount": 5000}' 127.0.0.1:50051 interface.grpc.servicer.ExpenseCategorizer/getExpenseCategoryUnary
```

## Redeploy
```bash
# Restart Home Analytics Service
kubectl replace --force -f /Users/aloksingh/git/home-stack/yaml/home-analytics-service.yaml --namespace=home-stack
```
```bash
# Restart Nginx to update DNS cache with restarted service IP
kubectl replace --force -f /Users/aloksingh/git/home-stack/yaml/dashboard-service.yaml
```
