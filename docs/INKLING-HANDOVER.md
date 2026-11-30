# Operator handover

## Service identification

| Item | Value |
| --- | --- |
| Model ID | `thinkingmachines/Inkling-2-Mini` |
| Release branch | `inkling-2-mini` |
| Release tag | `inkling-go-tools-mi50-20261130` |
| Go executable commit | `308f326b745c6ccfb117b8337a18369a38ee8a21` |
| Installation directory | `/home/jwyjohn/llama-dev/inkling-2-mini` |
| Docker image | `local/inkling-2-mini:go-mi50` |
| Container | `inkling-2-mini-go` |
| Host socket | `0.0.0.0:16001` |
| LAN client URL on this host | `http://192.168.1.175:16001/v1` |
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

## Function calls

The client declares functions in the `tools` array of a chat request.
The Go service returns the function name and arguments.
The client executes the function.

1. Set `tool_choice` for the request.

   | Value | Effect |
   | --- | --- |
   | `auto` | The model can answer with text or select a function. |
   | `none` | The service disables function calls for this turn. |
   | `required` | The model must select a declared function. |
   | `{"type":"function","function":{"name":"lookup"}}` | The model must call the declared function `lookup`. |

2. Read `choices[0].message.tool_calls` when the finish reason is `tool_calls`.

   For streaming, read `choices[0].delta.tool_calls`.
   Each array entry has an `index`.
   The service sends a call after the model completes its JSON arguments.

3. Read the function name and the JSON string in `function.arguments`.
4. Run the function in the client.
5. Append the full assistant message to the conversation.
6. Append a message with role `tool` for each result.

   Put the call ID in `tool_call_id`.
   Put the result in `content`.

7. Send the full conversation for the next turn.

Set `parallel_tool_calls` to `false` to receive at most one call per response.

## Use the conversation cache

1. Send the full message history with each request.
2. Keep the earlier messages, assistant reasoning, and reasoning settings the same.
3. Use the same `cache_salt` value for all turns in one conversation.
4. Read `usage.prompt_tokens_details.cached_tokens` in the response.

A positive value shows how many prompt tokens the service reused.
A restart clears the cache.
An intervening conversation can replace the saved prefix.
The client keeps the conversation history.

## Performance record

An earlier Go build processed an 8,192-token cold prompt at 2,248.50 input tokens/s and 118.55 output tokens/s.
That request produced 152 tokens on one MI50.
The input rate counts new prompt tokens.
The decode rate excludes the first output token.
The milestones are 2,500 input tokens/s and 300 output tokens/s.
These figures come from the archived Go run. [Measurement record](https://github.com/jwyjohn/lfm3-1.7b-mi50/blob/7fb9f26faaa20b1744c486851e0753fd482b0bbd/docs/INKLING.md)

## Archive

The release archive is `/home/jwyjohn/llama-dev/archives/2026-11-30-inkling-go-tools`.

| Archive item | Contents |
| --- | --- |
| `inkling-2-mini.bundle` | Git history, release branch, and release tag |
| `inkling-2-mini-go.tar` | Go service image for Docker |
| `inkling-go-model.tar.zst` | Target model, draft model, tokenizer, and execution plan |
| `MODEL-SHA256SUMS` | SHA-256 values for the six installed model files |
| `MODEL-ARCHIVE.sha256` | SHA-256 value for the compressed model archive |
| `SHA256SUMS` | SHA-256 values for the release files and identification records |
| `GIT-COMMIT`, `ENGINE-COMMIT`, `IMAGE-ID` | Release revision, executable revision, and Docker image ID |
| `deployment-check.json` | HTTP checks and the two-turn function call result |

The previous release is in the adjacent directory `2026-11-30-inkling-go`.
The two releases use the same model files. [Deployment and recovery](INKLING-DEPLOYMENT.md)
