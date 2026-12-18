# Inference Gate

One HTTP endpoint sends short prompts to a small model and longer jobs to a larger one. If a model times out, returns an error or sends an empty answer, the gateway tries the other model once.

## Replay support tickets

```mermaid
flowchart LR
  Bitext[Bitext CSV] --> Sample[Seeded sample] --> Workers[HTTP clients]
  Workers --> API[FastAPI gateway] --> Cache{Redis hit?}
  Cache -->|Yes| Answer[Response]
  Cache -->|No or disabled| Route[Select backend]
  Route --> Fast[Fast]
  Route --> Quality[Quality]
  Fast --> Answer
  Quality --> Answer
  Workers --> Report[Latency and throughput report]
```

[Bitext](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) provides synthetic support tickets under CDLA-Sharing-1.0. The workload script checks the CSV checksum and samples unique message strings without replacement. It uses seed 42. Only the instructions go to the model. No reference answers or expected labels are included.

### Reproduce the CPU run

Install the packages in the next section. Use these commands in three terminals with the same environment activated. Leave REDIS_URL unset.

```sh
OMP_NUM_THREADS=1 uvicorn batch_cpu:app --port 18461
```

```sh
CONCURRENCY=32 FAST_URL=http://127.0.0.1:18461 QUALITY_URL=http://127.0.0.1:18461 uvicorn gateway:app --port 18460
```

```sh
python workload.py --url http://127.0.0.1:18460 --requests 1000 --concurrency 32 --tokens 4
```

Both routes point to one SmolLM2-135M-Instruct process to isolate local generation from multi-model routing. The CPU worker waits 25 ms for compatible requests and processes up to 32 at once. The first batch counts toward latency. The timer excludes model startup and dataset preparation. Successful response times include HTTP and queue time. The script reports failures separately and exits with an error if any request fails.

### Measured results

The [CPU run](cpu-results.json) completed 1,000 of 1,000 requests in 308.6 seconds. The host had a two-core CPU quota. Other training and retrieval work shared the machine for part of the run, so these values describe one workload under contention.

| Metric | Observed |
| --- | ---: |
| Successful requests per second | 3.24 |
| Generated tokens per second | 12.96 |
| Median latency | 8.70 s |
| p95 latency | 17.01 s |
| p99 latency | 17.44 s |

The six-request example below uses different prompts, concurrency and output lengths. Comparing the two runs cannot isolate the effect of batching.

Use `--requests 10000` for a longer run or `--tokens 64` to measure longer responses. A four-token limit makes the test affordable on CPU and can truncate answers. The test measures serving performance only. For GPU comparisons use the Compose endpoint with Redis disabled, record the hardware, and keep the workload fixed across runs.

## Try it without a GPU

Use Python 3.12. The local backend downloads SmolLM2-135M-Instruct. It runs one generation at a time.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.51.3
OMP_NUM_THREADS=2 uvicorn cpu:app --port 8001
```

In another terminal, activate the same environment and run `uvicorn gateway:app`. Then try the following from a third terminal.

```sh
source .venv/bin/activate
curl localhost:8000/generate -H 'Content-Type: application/json' -d '{"prompt":"Explain a refund in one sentence."}'
python load.py --requests 6 --concurrency 2
```

Only the fast model runs in this example. To exercise fallback, move the CPU server to port 8002 and repeat the short request. The response should say quality. The unit tests simulate both routes and a complete outage.

In one CPU run all six requests completed. Median latency was 2.94 seconds and throughput was 11.76 generated tokens per second. This checks the HTTP path with a real model. Six requests tell us little about tail latency. GPU results are still unknown.

## Run vLLM

The Compose setup needs Linux, a compatible NVIDIA GPU, the NVIDIA container runtime and enough memory for both models. Stop the local gateway before running `docker compose up --build`. Wait for both models to finish loading.

- Fast uses Qwen2.5 0.5B. Quality uses Qwen2.5 3B with AWQ weights. Prompts over 500 characters or requests for more than 128 output tokens go to quality first. These thresholds are starting points.
- vLLM handles continuous batching and KV caching. Compose enables prefix caching. The two servers share one GPU on a single-GPU host. Adjust the memory fractions for your hardware.
- The gateway admits 16 jobs at a time by default. Set CONCURRENCY to change it. Jobs that wait longer than two seconds receive HTTP 429.
- Redis saves deterministic answers for five minutes. Change MODEL_VERSION when swapping weights. Disable REDIS_URL for cold benchmarks. Redis is required when configured.
- Open Grafana on localhost:3000. In Explore, use the provisioned Prometheus source. Try `DCGM_FI_DEV_GPU_UTIL`, `rate(gateway_calls_total[5m])` and `histogram_quantile(0.95, sum by (le) (rate(gateway_seconds_bucket[5m])))`. The DCGM exporter requests SYS_ADMIN for GPU counters. Use a trusted host.

Run `python load.py --requests 200 --concurrency 8 --hourly 1.50` with your actual total hourly infrastructure price. The example price is illustrative. The estimate divides elapsed hosting cost by newly generated tokens. Record failures alongside throughput. Repeat at several concurrency levels with the same prompts.

## Deploy to an existing AWS cluster

The manual Deploy to EKS workflow tests the gateway, pushes its image to ECR and applies eks.yaml. Configure GitHub OIDC, a restricted deployment role, an existing ECR repository and a production environment. Set AWS_REGION, DEPLOY_ROLE, EKS_CLUSTER and ECR_REPO as GitHub variables. Use the full ECR repository URI without a tag.

The cluster needs two schedulable NVIDIA GPUs and the NVIDIA device plugin. Each model gets one GPU. The services stay internal. Run `kubectl port-forward service/gateway 8000:8000` to try it. This manifest omits Redis and monitoring. Recreate deployments can interrupt service. The API has no authentication. Keep it private.

The Compose file passed configuration validation. The GPU containers and AWS workflow have not been run.
