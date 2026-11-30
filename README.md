[English](README.md) | [简体中文](README.zh-CN.md)

# inkling-2-mini-mi50

Single-stream text inference for Inkling-2-Mini on one 32 GiB AMD Instinct MI50 (gfx906). A static Go executable submits precompiled HIP megakernels directly to the Linux amdgpu/KFD driver. The target uses W8A8 quantization, and an FP16 DFlash2 drafter proposes tokens for verification. The Docker image contains the executable. The weights and tokenizer come from a read-only host mount.

The release supports **131,328 tokens for the prompt and output combined**. A 131,072-token prompt leaves room for 256 output tokens. The HTTP API supports text completions, streaming chat, function calls, and prefix reuse across turns.

| Cold prompt | Prefill (tokens/s) | Decode (tokens/s) | Greedy request |
| ---: | ---: | ---: | --- |
| 8,192 | 2,242.23 | 124.51 | 152 output tokens |
| 32,768 | 2,017.39 | 110.22 | 150 output tokens |
| 131,072 | 1,452.28 | 72.12 | 130 output tokens, top-3 logprobs |

These are single-request measurements from earlier Go builds on the same card. The 128K timing includes the cost of returning logprobs. See [Evaluation](#evaluation) for the measurement conditions and original records.

## Quick start

Run these commands from the repository root with a prepared KFD model pack. The [model weights](#model-weights) section covers pack preparation. If you have the local release archive, you can load its ready-built image and pack by following the [deployment guide](docs/INKLING-DEPLOYMENT.md).

```bash
# 1. Select the directory that contains plan.json and tensors.bin.
export INKLING_MODEL_DIR="${INKLING_MODEL_DIR:-$PWD/models/kfd-channel}"
test -s "$INKLING_MODEL_DIR/plan.json" && test -s "$INKLING_MODEL_DIR/tensors.bin"

# 2. Build the executable and the local Docker image.
./build.sh
docker build -f cmd/inkling-2-mini/Dockerfile -t local/inkling-2-mini:go-mi50 dist

# 3. Give the container the host's GPU device groups and start the service.
export INKLING_RENDER_GID=$(stat -c %g /dev/kfd)
export INKLING_VIDEO_GID=$(stat -c %g /dev/dri/card0)
docker compose up -d

# 4. Wait for model loading, then send a request.
curl -fsS --retry 60 --retry-all-errors --retry-delay 2 --max-time 3 \
  -o /dev/null -w '%{http_code}\n' http://127.0.0.1:16001/health
curl -fsS http://127.0.0.1:16001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"thinkingmachines/Inkling-2-Mini","messages":[{"role":"user","content":"What is 13 + 29?"}],"temperature":0,"reasoning_effort":"none","max_tokens":128}'
```

Compose publishes `0.0.0.0:16001` on the host and forwards it to port 8000 in the container. Clients use `http://<host>:16001/v1`. The service accepts requests without authentication. For a loopback-only native run, use `./dist/inkling-2-mini -model "$INKLING_MODEL_DIR" -listen 127.0.0.1:16001` with the GPU and port free.

## Requirements

| Component | Requirement |
| --- | --- |
| GPU | One 32 GiB MI50, gfx906, 60 compute units |
| Host | Linux/amd64 with the amdgpu driver, KFD, and access to `/dev/kfd` and the DRM render device |
| Container | Docker Engine and Docker Compose |
| Build | Go 1.27 for the executable. The repository includes the compiled gfx906 code objects. |
| Disk | About 27 GiB for the installed model pack. Allow additional space for the archive or conversion. |

## Model weights

The runtime reads an exported KFD pack. A Hugging Face snapshot is the input to the offline exporter. The release uses target revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` and draft revision `4f9088ea66c21f2b99ed657d1941c306b03e84d2`. [Target snapshot](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) · [DFlash2 snapshot](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

| File in the release pack | Contents |
| --- | --- |
| `tensors.bin` | Packed target and draft tensors plus execution data. 28,088,377,696 bytes. |
| `plan.json` | Buffer layout, instruction streams, and GPU address relocations |
| `tokenizer.json`, `tokenizer_config.json` | Vocabulary and tokenizer configuration |
| `chat_template.jinja`, `generation_config.json` | Reference chat template and generation settings |

To create the pack from the pinned snapshots, use the exporter from the archive tag on an available MI50. The conversion environment needs a gfx906-compatible ROCm PyTorch installation, NumPy and safetensors. After downloading the snapshots, allow 74 GiB free on the output filesystem, including a 20 GiB reserve. The output directory must be new. The example uses the Hugging Face CLI to download both snapshots. [Exporter and build notes](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/docs/INKLING.md#prepare-the-mounted-directory-once)

```bash
hf download thinkingmachines/Inkling-2-Mini --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --local-dir models/upstream/target
hf download incoai/Inkling-2-Mini-DFlash2 --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 --local-dir models/upstream/draft

work=$(mktemp -d)
git archive inkling-pre-go-archive-20261130 tools/inkling | tar -x -C "$work"
planner="$work/tools/inkling"
cp "$planner/vllm/lib/libinkling.so" "$planner/vllm/lib/libinkling_prefill.so" "$planner/inkling/"
(cd "$planner/inkling" && sha256sum -c ../release-libraries.sha256)
python3 "$planner/export.py" --model "$PWD/models/upstream/target" \
  --draft "$PWD/models/upstream/draft" --out "$PWD/models/kfd-channel"
```

For the pinned release pack, the SHA-256 of `tensors.bin` is `0127de05a2ab9ed0c513c1aa23b427524aaa99e7bcf1ec74832951cf6aa9f12f`. The archive also includes checksums for all six files.

## Design decisions

- **One GPU queue.** A Go worker owns the KFD queue and serves one request at a time. GPU code objects are embedded in the static binary. Python and ROCm user-space libraries are needed for conversion only when using the exporter above.
- **Two stages of inference.** The compact prefill megakernel processes long prompts in chunks of up to 8,192 tokens. Decode uses the resident target megakernel. The DFlash2 drafter proposes up to seven tokens, and the target verifies the block before the server commits output. Greedy and sampled requests both support DFlash2.
- **One active conversation cache.** The engine matches token IDs and `cache_salt` before it reuses KV and convolution state. Send the full history, including assistant reasoning, tool calls, and tool results. Keep earlier messages and settings stable. Read `usage.prompt_tokens_details.cached_tokens` to see how many positions were reused. Another conversation can replace the saved prefix.

## API

| Method and path | Use |
| --- | --- |
| `GET /health`, `GET /ping` | Check readiness. HTTP 200 has an empty body. |
| `GET /v1/models` | Read the model ID and `max_model_len`. |
| `POST /v1/chat/completions` | Text chat, reasoning, function calls, and optional SSE streaming |
| `POST /v1/completions` | Generate from a text prompt or token IDs. |
| `POST /tokenize`, `POST /detokenize` | Convert between text and token IDs. |
| `POST /reset_prefix_cache` | Clear the in-memory prefix cache. |

**Function calls.** Send declarations in `tools`. Set `tool_choice` to `auto`, `none`, `required`, or a named function. When `finish_reason` is `tool_calls`, read `message.tool_calls`. Streamed calls appear in `delta.tool_calls` with an `index` once their JSON arguments are complete. The client executes the function, appends the full assistant message and a `tool` message with the matching `tool_call_id`, and sends the history again. Set `parallel_tool_calls: false` to receive at most one call. [Two-turn example](docs/INKLING-DEPLOYMENT.md#check-a-function-call)

## Project layout

| Path | Responsibility |
| --- | --- |
| [cmd/inkling-2-mini](cmd/inkling-2-mini) | Server entry point and scratch Docker image |
| [internal/kfd](internal/kfd) | Device access, memory allocation, AQL queue, and kernel dispatch |
| [internal/inkling](internal/inkling) | Pack loading, prefill, decode, speculative verification, and replay |
| [kernels/inkling](kernels/inkling) | HIP megakernels and compiled gfx906 code objects |
| [internal/server](internal/server), [internal/tokenizer](internal/tokenizer) | HTTP API, chat and tool framing, and tokenization |
| [compose.yaml](compose.yaml), [docs](docs) | Container configuration, operator handover, and recovery |

## Evaluation

**Performance.** Each row in the opening table used a cold MATH-500 #133 prompt, DFlash2, and greedy decoding. Prefill counts newly computed input tokens. Decode excludes the first output token. The 8K and 32K requests returned no logprobs. The 128K request also returned the top three logprobs per token. The interim targets are 2,500 prefill and 300 decode tokens/s. [8K measurement](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/benchmarks/inkling-2-mini_greedy_depth.json) · [32K and 128K measurements](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/benchmarks/inkling-2-mini_scored_verify.json)

**Answer quality.** An earlier Go build answered 4/5 MATH-500 and 3/5 GPQA-Diamond questions correctly in a fixed-seed greedy check. Two responses reached the 4,096-token limit. One GPQA response selected the wrong option. [Per-question results](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/benchmarks/inkling-2-mini_sampled.json)

**Tool round trip.** In the deployment check, the model called `get_order_status` for order `ZX42`. After the client supplied the result, the model returned the confirmation code `PINE-847`. The second turn reused 192 of 213 input tokens. The release archive contains the HTTP results in `deployment-check.json`. [Operator handover](docs/INKLING-HANDOVER.md#archive)

Run `go test ./...` for the Go unit tests. For one live check, follow the [function-call procedure](docs/INKLING-DEPLOYMENT.md#check-a-function-call).

## License

The repository code is released under the [Unlicense](LICENSE). The target and draft model cards list Apache 2.0 for the weights. [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
