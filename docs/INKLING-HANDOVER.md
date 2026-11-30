# Operator handover

## Service identification

| Item | Value |
| --- | --- |
| Model ID | `thinkingmachines/Inkling-2-Mini` |
| Release branch | `inkling-2-mini` |
| Release tag | `inkling-go-mi50-20261130` |
| Installation directory | `/home/jwyjohn/llama-dev/inkling-2-mini` |
| Docker image | `local/inkling-2-mini:go-mi50` |
| Container | `inkling-2-mini-go` |
| Host socket | `0.0.0.0:16001` |
| Container socket | `0.0.0.0:8000` |
| Hardware | One AMD Instinct MI50, 32 GiB, gfx906 |

## Operation

The Go process uses the Linux Kernel Fusion Driver (KFD).
One GPU worker processes one request at a time.
Other requests wait in a queue.
The target model uses INT8 weights and activations for quantized operations.
The DFlash2 draft model uses FP16.
The GPU code objects are part of the executable.
The host supplies the weights through a read-only mount.

The model can use 131,328 tokens for each request.
This limit includes the prompt and the output.
Use `/v1/chat/completions` for text conversations.
Use `/v1/completions` for plain text prompts.

## Use the conversation cache

1. Send the full message history with each request.
2. Keep the earlier messages, assistant reasoning, and reasoning settings the same.
3. Use the same `cache_salt` value for all turns in one conversation.
4. Read `usage.prompt_tokens_details.cached_tokens` in the response.

A positive value shows how many prompt tokens the service reused.
A restart clears the cache.
An intervening conversation can replace the saved prefix.
The service does not store a separate transcript for each client.

## Performance record

The previous Go release processed an 8,192-token cold prompt at 2,248.50 input tokens/s and 118.55 output tokens/s.
That request produced 152 tokens on one MI50.
The input rate counts new prompt tokens.
The decode rate excludes the first output token.
The milestones are 2,500 input tokens/s and 300 output tokens/s.
These figures come from the archived Go run. [Measurement record](https://github.com/jwyjohn/lfm3-1.7b-mi50/blob/7fb9f26faaa20b1744c486851e0753fd482b0bbd/docs/INKLING.md)

## Archive

The local archive directory is `/home/jwyjohn/llama-dev/archives/2026-11-30-inkling-go`.

| Archive item | Contents |
| --- | --- |
| `release/inkling-2-mini.bundle` | Git history and release tags |
| `release/inkling-2-mini-go.tar` | Docker image for this release |
| `inkling-go-model.tar.zst` | Target model, draft model, tokenizer, and execution plan |
| `release/MODEL-SHA256SUMS` | SHA-256 values for the six files in the model directory |
| `lfm3-workspace.tar.zst` | Previous LFM3 workspace and linked Git worktrees |
| `inkling-legacy.tar.zst` | Previous Inkling workspace and earlier weight formats |
| `lfm3-docker.tar.zst` | Previous LFM3 images and container file systems |
| `experiments.tar.zst` | Temporary files from previous experiments |
| `release/inkling-2-mini-vllm.tar` | Archived vLLM image |

The tag `inkling-pre-go-archive-20261130` identifies the source before cleanup.
Use the release image and model archive together. [Deployment and recovery](INKLING-DEPLOYMENT.md)
