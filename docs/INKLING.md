# Inkling-2-Mini on one MI50

The `inkling-2-mini` branch provides a second Go executable. It uses the project's KFD driver, tokenizer and OpenAI HTTP server. One AQL queue runs Inkling's W8A8 target, compact prefill, single-token decode, FP16 DFlash2 proposer and two- to eight-row verifier. The Go service performs prefix matching and owns the target KV, convolution state, captured features and draft KV. Greedy and temperature-sampled requests use DFlash2, including the default temperature of 1. For sampling, the verifier produces all FP32 target logits for up to eight rows. The host applies temperature, min-p, top-k and top-p, draws one token from the target distribution, and advances to the next row only while its sampled token matches the proposal. A mismatch emits the sampled correction and ends the block. Output logprobs are computed from the original target logits for each emitted token. The block verifier also supports repetition, frequency and presence penalties, logit bias and minimum output length. It updates penalty history only for emitted tokens. A plain greedy request can use device winners again from the first block that starts after the minimum length is met. Token allow-lists use the single-token target sampler.

## Build and serve

Build on Linux/amd64 with the Go version in `go.mod`.

```bash
./build.sh inkling-2-mini
./dist/inkling-2-mini -model /path/to/inkling-kfd-pack -listen 127.0.0.1:8000
```

The exported pack contains the target and drafter. Mount the whole directory read-only. The serving container is a static Go binary in a scratch image and needs access to the host's MI50 devices.

```bash
docker build -f cmd/inkling-2-mini/Dockerfile -t inkling-2-mini:kfd dist
docker run --rm --device /dev/kfd --device /dev/dri \
  --mount "type=bind,src=/path/to/inkling-kfd-pack,dst=/models/inkling-2-mini,readonly" \
  -p 127.0.0.1:8000:8000 inkling-2-mini:kfd
```

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"thinkingmachines/Inkling-2-Mini","messages":[{"role":"user","content":"What is 13 + 29?"}],"temperature":0,"chat_template_kwargs":{"reasoning_effort":"none"},"max_tokens":96}'
```

Text chat supports system, user and assistant messages, reasoning, and streaming. Send prior messages again on subsequent turns. The `usage.prompt_tokens_details.cached_tokens` field counts reused input positions. An exact prompt can also reuse its saved last-row output. A different `cache_salt` starts a separate history. The cache holds one session at a time. The HTTP service also exposes completions, tokenize, detokenize, models and reset_prefix_cache. Chat tools and multimodal inputs are outside this backend's interface.

When a new turn extends the current prompt, the engine retains that prompt as the parent checkpoint. Editing the follow-up can then reuse the parent after the engine verifies the shared token IDs and session salt. The two checkpoint buffers rotate as the conversation advances. With the default DFlash2 pack the extra buffer uses 147,800,064 bytes of VRAM. The original exported weight pack works with both versions.

The Go worker can also resume inside the last eight positions of a complete parent checkpoint if an earlier message is edited after a follow-up. The actual write frontier limits the available rewind, including tentative writes from speculative verification. An edit before the parent boundary invalidates the old descendant.

On a multi-chunk prefill with a free parent bank, the engine saves the state at the boundary before the final chunk. A later edit can resume there after the session salt and prefix IDs match. The ordinary conversation parent takes priority. For a KV-only intermediate block the engine tracks how many more input rows are needed to reconstruct the final convolution and DFlash2 feature history. A checkpoint that needs 2,062 more tokens can serve a suffix of that length or longer, and the new rows replace the entire feature ring. A complete intermediate checkpoint can also return its saved final-row logits on an exact retry. Both paths use the existing two banks and cold prefill chunk sizes.

Each complete checkpoint also keeps the final prompt row's original target logits in VRAM. The two output buffers use 809,452 bytes each. Retrying a greedy prompt with a different temperature, penalties or requested logprobs can reuse every input position and apply the new sampler to those logits. The compact prefill and single-row prompt kernels write their result directly into the active checkpoint. Ordinary greedy decode steps still return only their winner and hidden state.

A one-token request for an exact current or parent prompt samples its saved output in place. The target KV, DFlash2 state and both prompt checkpoints stay available for the next turn. This also supports requests for the raw logprobs of the first token. The session salt and complete prefix must match, and a KV-only chunk still needs its required suffix.

On MATH-500 #133 a chat client preserved the first assistant message's reasoning and answer when asking a follow-up. Reading one token from the initial 8,192-token prompt between turns previously reduced the follow-up cache hit to 8,192. The new build retained 8,343 of 8,369 input positions, including 151 processed assistant tokens. Its 58 follow-up output tokens and every reported top-three logprob matched the previous build's uninterrupted conversation. Reading one token from the parent again and then one from the follow-up reused the full follow-up prompt and reduced that last request from 223.3 to 11.3 ms end to end. [Single-session checkpoint read measurements](../benchmarks/inkling-2-mini_checkpoint_read.json)

The compact prefill kernel requires at least 32 input rows. For 9 to 31 new tokens the host uploads the IDs and positions once, then dispatches the existing verifier backbone in groups of up to eight rows on the same queue. Each group writes the target KV and DFlash2 features for the next one. Only the final prompt row needs a vocabulary projection. A single remaining row uses the ordinary fused decode head.

On the chat follow-up above, the 26 new tokens ran in groups of 8, 8, 8 and 2. Prefill fell from 181.7 to 139.4 ms (143.08 to 186.46 uncached tok/s), and the complete request fell from 728 to 699 ms. Both builds reused the same 8,343 prompt tokens and returned the same 58 output IDs. The two groupings produced different raw logprobs. All 58 positions matched exactly when the previous build received the same four groups as separate admissions. Replaying the full prompt then hit all 8,369 positions and returned the saved first-row scores. [Short prefill measurements and grouped control](../benchmarks/inkling-2-mini_short_prefill.json)

During compact prefill the Go worker can sleep until KFD reports GPU completion. The queue owns an auto-reset event, and the worker checks the AQL signal after each wake. The shared event mailbox occupies 32 KiB of host-visible memory. If event creation is unavailable the server logs the reason and uses polling. DFlash2 proposals, verification and single-token decode keep their low-latency polling path. [AMD signal ABI](https://github.com/ROCm/ROCR-Runtime/blob/amd-staging/runtime/hsa-runtime/inc/amd_hsa_signal.h) · [Linux KFD event implementation](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_events.c)

## Serve through vLLM

The vLLM image uses the same frozen gfx906 device programs as the Go service. The image installs the release HIP host libraries from `tools/inkling/vllm/lib`. Its build checks that the device objects embedded in the two standard libraries are byte-identical to the ones embedded in Go. The model adapter registers `InklingMI50ForCausalLM` with vLLM. The vLLM scheduler and worker coordinate prefix hits with the target and draft state. The default command enables single-stream DFlash2 with a W8A8 target, an FP16 draft, an 8,192-token prefill chunk and 131,328 total positions.

Build from the repository root using the LFM3 project's local `local/lfm3-gfx906:v2-slim` runtime image. To compile the four HIP libraries separately in its gfx906 development environment, run `kernels/inkling/build.sh --vllm-libs /path/to/output`. Clang includes build-specific symbol names in the linked files. The final image contains vLLM, the plugin, HIP libraries and conversion tools. Supply the target and draft weights at startup.

```bash
docker build -f tools/inkling/vllm/Dockerfile -t local/lfm3-inkling:vllm .
docker run --rm --device /dev/kfd --device /dev/dri --ipc=host \
  --mount type=bind,src=/path/to/mi50-channel-output,dst=/models/Inkling-2-Mini-MI50,readonly \
  --mount type=bind,src=/path/to/Inkling-2-Mini-DFlash2,dst=/models/Inkling-2-Mini-DFlash2,readonly \
  -p 127.0.0.1:18150:8000 local/lfm3-inkling:vllm
```

### Measured cold throughput

Each row uses a single cold MATH-500 #133 request at temperature zero with DFlash2, no output logprobs and a naturally terminated answer of 120°. Prefill counts newly computed prompt tokens. Decode excludes the first output token.

| Input tokens | Generated tokens | Prefill tok/s | Decode tok/s | Measured vLLM image and results |
| ---: | ---: | ---: | ---: | --- |
| 8,192 | 152 | 2,176.25 | 126.60 | [075e6175a06b](../benchmarks/inkling-2-mini_vllm_verified_replay.json) |
| 32,768 | 150 | 2,019.66 | 110.82 | [7b94bb7b4b8a](../benchmarks/inkling-2-mini_vllm_prefill_resume.json) |
| 131,072 | 130 | 1,455.13 | 84.17 | [075e6175a06b](../benchmarks/inkling-2-mini_vllm_verified_replay.json) |

### Single-stream DFlash2 sampling in vLLM

The verifier applies the request's logit bias to each target row before repetition penalties. For random sampling it applies min-p after temperature scaling. The bonus row uses the output length the request would have after accepting all proposals. For eligible top-k requests the worker passes the proposed positions and the bonus position through vLLM's existing vocabulary filter together. Raw output logprobs retain the target scores before sampling constraints.

One cold 8,192-token run of MATH-500 #133 used temperature 0.8, top-k 40, top-p 0.9, a fixed seed and three raw logprobs. Decode increased from 31.32 to 40.20 tok/s and prefill measured 1,967.90 and 1,943.10 tok/s respectively. Both versions answered 120° and returned identical token IDs and logprobs across all 179 outputs. Each accepted 137 of 261 proposals in 38 rounds. A 12-token retry reused 8,191 input positions. With min-p 1 and a +70 logit bias for token 15, the new build selected that token 12 times. The prior build selected it zero times. Each timing is one observation, including first use of the sampler. [Paired requests and sampling settings](../benchmarks/inkling-2-mini_vllm_block_sampling.json)

### DFlash2 verification and checkpoint measurements

During an exact greedy replay the proposer can combine tokens from consecutive recorded verification blocks. The merged block must fit the current output budget and preserve each original verifier row group and 64-key KV partition. The target scores every proposed token again. A difference in the sampled prefix ends the merged replay and DFlash2 resumes from the target features.

On the 8K MATH-500 #133 prompt, replay reused 8,191 positions and went from 31 to 24 target verification rounds. All 152 output IDs matched the cold turn and replay decode went from 151.03 to 185.71 tok/s. The follow-up included the prior assistant reasoning and answer. It reused 8,343 of 8,369 prompt positions, answered 60°, and matched the reference for all 58 output IDs and their raw top-three logprobs. At 128K the replay reused 131,071 positions. Verification fell from 29 rounds to 27 and decode rose from 94.77 to 101.80 tok/s. Both images generated the same 130 tokens on cold and replayed requests. [Replay measurements and follow-up comparison](../benchmarks/inkling-2-mini_vllm_verified_replay.json)

When vLLM confirms cancellation after the first prompt output, the scheduler retains the saved prompt and any acknowledged assistant positions that still fit in the target's rewind window. It counts all scheduled writes against that window, including a verification block in flight. DFlash2 reuses draft KV through the cancelled prompt and rebuilds subsequent projections from the verified target features.

Cancellation before the first output can also retain the last completed prefill chunk. The synchronous worker confirms its position before the core processes pending aborts. The in-process ROCm client gives HTTP handlers time to run between chunks. A retry can resume from the live KV when its cache salt and prefix tokens match and its remaining input can rebuild the required DFlash2 features.

On a 32,768-token MATH-500 #133 prompt, the client requested cancellation during the second 8,192-token chunk. vLLM returned the terminal abort event before any output tokens. The sampled retry reused 16,384 positions and launched the remaining two chunks. Its 261 output IDs, text and every raw top-three logprob matched the uninterrupted cold reference. Retry prefill took 9.135 seconds and decode reached 48.65 tok/s. The earlier cold reference took 16.752 seconds for prefill and reached 48.43 decode tok/s. With an empty prompt cache and greedy sampling the new build measured 2,019.66 prefill and 110.82 decode tok/s, compared with 2,008.62 and 109.85 previously. [Prefill cancellation, retry and cold measurements](../benchmarks/inkling-2-mini_vllm_prefill_resume.json)

On one 8K MATH-500 #133 conversation the client cancelled after nine streamed tokens, received the terminal `abort` event and sent a follow-up containing the first eight assistant tokens. The previous release recomputed all 8,227 input positions. The new release reused 8,200 and computed 27. Prefill fell from 4.627 to 0.901 seconds and end-to-end time from 8.645 to 4.318 seconds. Both answered 60°. Follow-up decode measured 82.43 tok/s over 331 outputs on the old build and 80.50 tok/s over 275 on the new build. An independent control ended the parent normally after nine tokens. Its 275 follow-up token IDs and every top-three logprob matched the cancelled session. [Interrupted-session measurements and control](../benchmarks/inkling-2-mini_vllm_abort.json)

For synchronous DFlash2 decode, the vLLM worker uploads the token IDs, sequence lengths, discard flag and draft counts together. It takes consecutive positions from a device table. The normal prefill path uses the same input buffers. On the paired 8K chat request, cold decode moved from 123.97 to 125.45 tok/s and exact-prompt replay from 149.28 to 150.74 tok/s. Both builds returned the same 152 tokens on each request and accepted 120 proposals in 31 rounds. In an isolated MI50 timing of 24 input preparations per path, the median time including synchronization fell from 167.7 to 43.4 microseconds. [Verification input measurements](../benchmarks/inkling-2-mini_vllm_verify_inputs.json)

When the greedy verifier returns only winning IDs and the prompt has at most 8,192 tokens, the proposer starts using per-conversation statistics after eight fresh draft blocks to estimate the cost of shortening each verification block. It weights each omitted token by its chance of matching and the conversation's modeled time per emitted token. The selected width stays in the same verifier row group and global KV partition. On the 8K question this reduced proposals from 182 to 177, with 120 accepted in 31 rounds and all 152 output IDs matching. Cold decode measured 126.58 tok/s and replay reached 151.03 tok/s with 8,191 cached positions. A 32K trial accepted one fewer token and measured 109.66 tok/s against the recorded 110.82. The release applies the adjustment only to short prompts. [Width decisions and measurements](../benchmarks/inkling-2-mini_vllm_short_greedy_cost.json)

At 128K, emitting the 129 tokens following the first took 1.559 s. At 300 tok/s the same work would need to finish in 0.430 s. A host scheduling trial valued each extra verifier row against the observed token rate of recent fresh draft blocks. This reduced speculative rounds from 28 to 25, while single-token steps rose from 7 to 13. Cold decode took 1.558 s and exact-replay decode fell from 94.61 to 93.68 tok/s. Both versions answered correctly, but their token sequences diverged after the first 84 outputs. The release retains the per-block width policy at 128K. [128K trial and counters](../benchmarks/inkling-2-mini_vllm_long_depth.json)

On MATH-500 #133, the greedy vLLM verifier accepted 120 of 182 proposals over 31 rounds at 8K. Earlier vLLM scheduling verified 214 proposals for the same 120 accepts. The current cold request measured 2,145.45 prefill and 124.71 decode tok/s. The previous vLLM release measured 2,179.88 and 118.25 on the same input IDs. A follow-up hit 8,192 of 8,229 prompt tokens and reached 144.85 decode tok/s. Both turns returned all 152 and 144 reference output IDs respectively. Each rate is a single observation. [vLLM integration measurements](../benchmarks/inkling-2-mini_vllm_port.json)

The vLLM worker saves the boundary before the final prompt chunk when the parent checkpoint buffers are available. It reports the saved length and required suffix to the scheduler. An edit can resume there if every token up to the boundary matches and the new suffix can rebuild the draft features that history-only prefill omitted.

When a chunk has no output token, the worker can skip computing output logprobs and selecting a token for that chunk. With native temperature sampling it still draws the same exponential noise on the same generator, including vLLM's usual offset adjustment for a discarded seeded sample. Earlier chunks can stop after the final global KV write once enough rows remain to rebuild all DFlash2 features before the saved boundary. Requests that previously retained a complete intermediate checkpoint can still reread its last-row scores.

On a cold 32,768-token MATH-500 #133 request at temperature 1, top-p 0.9 and a fixed seed, both builds answered 120° and returned identical token IDs and top-three logprobs across all 261 outputs. The new worker stopped after KV for the first two 8,192-token chunks and retained a complete third chunk. Prefill took 17.632 s compared with 17.790 s. Decode measured 43.34 and 42.99 tok/s respectively, including output scoring. A subsequent one-token read of the 24,576-token checkpoint returned the same scores and 24,575 reported cache hits on both builds. [Paired sampled prefill and boundary results](../benchmarks/inkling-2-mini_vllm_discarded_prefill.json)

An exact request capped at one output token can read the current or parent prompt checkpoint. The worker gives the sampler a view of the saved hidden row and a copy of any saved vocabulary scores. Both checkpoints, the live KV and the DFlash2 history remain available to the next turn. vLLM reserves the last prompt position as a sampling row and reports the preceding positions as cache hits.

In an 8K conversation, the client read the first token with top-three logprobs, then sent a follow-up containing the assistant's reasoning and visible answer. The follow-up reused 8,343 of 8,369 prompt tokens, up from 8,192. Prefill took 134.22 ms compared with 201.82 ms. All 58 output IDs agreed across builds. The ordered top three agreed at 42 of 58 positions with the previous build, which recomputed 177 prompt rows. Every reported score matched an earlier run that computed the same 26 rows. Reading the parent and then reading the follow-up's first token took 23.00 ms and 22.45 ms respectively. The previous build took 29.19 ms and 225.36 ms. [Checkpoint read measurements and score comparisons](../benchmarks/inkling-2-mini_vllm_checkpoint_read.json)

For a 32,768-token MATH-500 prompt, changing “largest” to “smallest” left 32,752 common input tokens. The edited request reused 24,576 tokens and computed the final 8,192. Prefill took 4.902 s, down from 16.821 s, and end-to-end latency fell from 19.673 s to 7.759 s. Both builds returned the same 184 output tokens and identical top-three logprobs. Edited decode was 64.61 tok/s on both. [Paired vLLM edit measurements](../benchmarks/inkling-2-mini_vllm_chunk_checkpoint.json)

The vLLM DFlash2 worker retains 61 positions for prompt and live rewinds. Its convolution ring has 64 rows including the three preceding taps. Its feature ring has 2,109 rows. For compact chunks of 32 to 63 rows, a second instruction table selects dense output projection and the existing convolution operation. The scheduler counts all speculative writes. The default worker used 30.10 GiB of model-load memory. On an 8K prompt, an edit 40 tokens from the end reused 8,152 positions and reduced prefill from 3.659 s to 0.139 s. Both responses and the edited first-token scores matched the previous release. [Paired measurements](../benchmarks/inkling-2-mini_vllm_61_rewind.json)

On the same 32K edit, the worker reused all 32,752 common tokens. Computing the 16 new positions took 0.987 s including the first scored sample. The complete response took 3.929 s and answered 60°. An independent run first prefilled the shared prefix from an empty cache, then appended the same 16 positions. All 183 output IDs and their top-three logprobs matched the rewind exactly. The earlier 8,192-row edit shared the first 14 output IDs with these two runs and reached the same answer in 184 tokens. [Tail edit, cold timings and independent control](../benchmarks/inkling-2-mini_vllm_tail_rewind.json)

The vLLM worker also restores the complete parent checkpoint when an edit falls inside its retained window. In the same 32K conversation, a follow-up containing the original answer reused 32,917 of 32,943 positions. Editing the earlier question after that follow-up reused 32,752 positions, up from zero in the previous release. Prefill fell from 16.297 to 0.088 seconds and the full edited request from 18.840 to 2.693 seconds. Both builds answered 60°. Scored decode measured 72.57 and 70.67 tok/s respectively on the different output sequences. All 183 revised output IDs and top-three logprobs matched the independent shared-prefix control. [Parent edit comparison](../benchmarks/inkling-2-mini_vllm_parent_tail.json)

The vLLM worker keeps the parent's DFlash2 candidate history alongside its prompt checkpoint. On a return to that exact prompt it checks the committed tokens and draft limit at each round. A matching prior rejection can be emitted by the verifier's bonus row when the stop settings, row group and global KV partition stay the same.

The worker projects draft KV when it has to build a new candidate table. A table hit leaves the physical draft window at its last projected position. If a later round misses, the proposer restores the shared rows and projects the missing target features through the current anchor.

On one 32K MATH-500 conversation, a one-token extension reused all 32,768 prompt positions. Returning to the parent saved 28 draft KV projection calls (27 short and one batched). Both builds made 34 target verification calls and produced the same 150 tokens. Replay decode was 130.65 tok/s before and 130.59 after. A 24-token retry resumed the draft network twice and matched all 24 previous token IDs. Cold prefill/decode was 2,015.16/110.07 tok/s before and 2,013.18/110.07 after. [Request timings and projection counts](../benchmarks/inkling-2-mini_vllm_draft_window.json)

In one 8K MATH-500 conversation, a one-token follow-up reused the original 8,192 positions. Returning to the parent then ran zero draft blocks, down from 31. Both versions ran 31 target verification blocks and produced the same 152 tokens. Parent replay decode increased from 124.23 to 149.39 tok/s. Cold prefill/decode measured 2,172.27/124.53 and 2,164.01/124.48 tok/s respectively. [Paired vLLM replay measurements](../benchmarks/inkling-2-mini_vllm_parent.json)

A client can change the stop IDs when replaying the same prompt. Adding `<|end_message|>` to the 8K request made both vLLM builds stop at output token 140. Reusing the existing DFlash2 tables removed all 30 draft forward calls. Target verification still accepted 109 of 171 proposals over 29 blocks. On this request, decode rose from 120.69 to 137.09 tok/s and wall time fell from 1.189 to 1.051 seconds. The cold requests generated the same 152 tokens at 125.03 and 125.40 decode tok/s. [Changed-stop replay measurements](../benchmarks/inkling-2-mini_vllm_stop_replay.json)

With DFlash2 active, an ordinary sampled prefill of 9 to 31 input rows can use the existing verifier backbone in consecutive groups of up to eight. Each group writes target KV, convolution history and draft features on the same stream. Only the final hidden row needs vocabulary scores. Requests for prompt logprobs retain the full-row path.

On a follow-up containing the full assistant reasoning, 8,343 of 8,369 input tokens hit the cache. The 26 remaining rows ran in groups of 8, 8, 8 and 2. After the logprobs path had been used once on each server, follow-up prefill fell from 175.85 to 134.88 ms and wall time from 679.87 to 638.78 ms. Both builds produced the same 58 tokens. The previous vLLM build and the grouped build had identical top-three order at 41 of 58 positions. The grouped vLLM and Go/KFD controls agreed on all 58 top-three orders, with a maximum common logprob difference of 0.00000191. [Short follow-up timings and score comparison](../benchmarks/inkling-2-mini_vllm_short_prefill.json)

For synchronous greedy requests with raw output logprobs, vLLM consumes the target verifier's accepted IDs through the first correction or bonus. After removing rejected positions, the output parser gathers the requested scores from the full vocabulary of each emitted row. It uses the same tie-inclusive rank as the vLLM sampler.

On a cold 8,192-token MATH-500 #133 request with top-three logprobs, the verifier checked 214 proposals in 31 rounds. Scoring the 151 emitted verifier rows instead of all 245 scheduled rows brought decode from 65.92 to 80.75 tok/s in one paired run. Both releases returned the same 152 tokens, including the first prefill output, and identical top-three logprobs at every position. [Cold greedy logprobs comparison](../benchmarks/inkling-2-mini_vllm_greedy_emitted_scores.json)

On the same 8,369-token follow-up, the first top-three request after server startup took 2.453 s, down from 3.258 s. Decode on this request went from 33.73 to 38.29 tok/s. After warm-up it went from 118.71 to 119.37 tok/s. Both versions reused 8,343 prompt tokens and returned identical token IDs and top-three logprobs for all 58 positions. The ordinary 8K cold turn measured 2,167.01 prefill and 124.13 decode tok/s, compared with 2,186.27 and 124.72 in the previous single observation. [Paired vLLM measurements](../benchmarks/inkling-2-mini_vllm_greedy_logprobs.json)

For temperature sampling with DFlash2, vLLM still selects the bonus token, decides which proposals to accept, and draws the correction. The synchronous worker retains the original target logits until the output parser knows which positions emitted tokens. It computes raw output logprobs and ranks for those positions. Single-token sampled steps can use the same score gather.

The 32,768-token MATH-500 #133 request at temperature 1, top-p 0.9 and seed 20261127 emitted 246 of 412 scheduled verifier rows over 77 rounds. Against the recorded cold worker with the same input, scored decode rose from 43.34 to 48.43 tok/s. Prefill including the first sample measured 1,956.04 tok/s, up from 1,858.43. The wall time fell from 23.653 s to 22.142 s. All 261 output IDs and every top-three logprob matched, and both responses ended at 120°. [Raw score timings and comparisons](../benchmarks/inkling-2-mini_vllm_emitted_scores.json)

To prepare the vLLM target mount from the official snapshot, choose an empty output directory and run the following once. The target and draft revisions are listed below. The same W8A8 directory can be passed to the Go pack exporter.

```bash
mkdir -p /path/to/mi50-channel-output
docker run --rm --device /dev/kfd --device /dev/dri --ipc=host \
  --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
  --mount type=bind,src=/path/to/Inkling-2-Mini,dst=/target,readonly \
  --mount type=bind,src=/path/to/mi50-channel-output,dst=/output \
  --entrypoint sh local/lfm3-inkling:vllm -ec '
    cd /opt/inkling-pack
    python3 pack.py /target /output --w13-scale channel --w2-scale channel
    python3 pack_verify.py /target /output
    python3 metadata.py /target /output
  '
```

## Prepare the mounted directory once

The exporter accepts either the official target snapshot or an existing `mi50-channel-output` directory containing `verify-projections.pack`. Use target revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` and draft revision `4f9088ea66c21f2b99ed657d1941c306b03e84d2`. The default plan supports 131,328 total positions and 8,192 tokens per prefill chunk. [Target snapshot](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) · [DFlash2 snapshot](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

```bash
tools/inkling/export.sh /path/to/Inkling-2-Mini /path/to/Inkling-2-Mini-DFlash2 /path/to/inkling-kfd-pack
```

Run the one-time conversion with the MI50 free. From official weights the exporter verifies the target shard, converts the expert matrices and attention projections to the release layouts, and removes its temporary W8A8 directory after export. Allow 74 GiB free on the destination filesystem, including the 20 GiB reserve. An existing W8A8 directory skips quantization and needs about 27 GiB for the output plus the reserve.

Converting the pinned snapshots on the 16 GiB host reproduced the pack used in the MI50 chat check byte for byte. This comparison covered the 28,088,377,696-byte tensor file, the plan with 38,925 relocations, the tokenizer files, chat template and generation configuration.

Set `INKLING_PACK_IMAGE=local/lfm3-inkling:vllm` to use this branch’s vLLM image for export. The helper also supports its original default image, `local/inkling-2-mini-mi50:w8a8`, and checks the two HIP libraries before export. It runs this branch's offline planner with those libraries. The planner applies the target's device layouts, converts the draft checkpoint to FP16, and writes instruction streams, tensor offsets and relocations. The Go loader uploads them and binds the addresses for its own GPU process. For the Go deployment, ROCm, PyTorch and Python run during export. The Go serving process talks directly to KFD.

Alternatively, in the gfx906 development environment with hipcc, GNU objcopy, the ROCm clang-offload-bundler, ROCm PyTorch, NumPy and safetensors installed, build the planner libraries and run it directly:

```bash
kernels/inkling/build.sh
python3 tools/inkling/export.py --model /path/to/mi50-channel-output \
  --draft /path/to/Inkling-2-Mini-DFlash2 --out /path/to/inkling-kfd-pack
```

## Kernel provenance

The target and prefill code objects are extracted from the existing Inkling W8A8 release at source revision `d3705875b7dbeab62b5b202725b9f564110f7485`. The HIP and header files under `kernels/inkling` match that revision. The offline planner defaults to the FP16 drafter and channel-scaled target weights used for the release measurements.

| Embedded gfx906 ELF | SHA-256 |
| --- | --- |
| libinkling.co | `0ef3b2fc76e5fea60e63891402c9cbb92d0cb11e8bc79cd7f1658ebb24cca5e0` |
| libinkling_prefill.co | `ebb3902d68d120d02e17123506f467210302817224abcc338a655ac35a402d0b` |

## Migration check

On a 32 GiB MI50, MATH-500 question 133 was submitted through the native chat endpoint followed by a second question in the same conversation. Both rendered input token sequences and all 152 and 144 generated token IDs respectively matched the saved HIP-service responses. The target accepted 120 of the 214 draft tokens verified on the cold turn. Rates below use uncached prompt tokens divided by prefill time and generated tokens after the first divided by decode time.

| Turn | Input | Cached | Prefill tok/s | Decode tok/s | Answer |
| --- | ---: | ---: | ---: | ---: | --- |
| Cold | 8,192 | 0 | 2,247.34 | 118.62 | 120° |
| Follow-up | 8,229 | 8,192 | 269.05 (37 new tokens) | 146.74 | 60° |

The recorded HIP cold baseline on the same prompt was 2,175.66 prefill and 118.11 decode tok/s. These are single-conversation measurements. The long-context checks below use the same question with longer source excerpts.


The draft cache also preserves the oldest 256 rows of the first full DFlash2 window (5 MiB). On a new request it restores only rows covered by the verified target prefix. Each target request limits the shared draft prefix, including one-token and scored requests that bypass the proposer. The physical ring and its saved head remain available until the next projection. A cache miss prevents any reuse of those rows. Intermediate target prefill chunks retain the final convolutions and feature captures whenever fewer than 2,062 prompt positions remain.

A cold 8,229-token conversation exercises this chunk boundary. Its 144 output tokens and all prompt IDs matched the isolated vLLM reference. The cold run reached 2,174.44 prefill and 144.43 decode tok/s. An exact replay reused all 8,229 positions and returned the same 144 tokens at 169.03 decode tok/s.

The edited-follow-up check used one conversation on the native HTTP endpoint. The 8,192-token cold turn generated 152 tokens at 2,245.56 prefill and 118.52 decode tok/s. An intermediate follow-up requested one output token, then its user message was rewritten. The revised prompt reused 8,192 of 8,229 input tokens and reached 269.90 prefill tok/s on its 37 new tokens and 144.56 decode tok/s over the reply. All 144 output tokens matched the independent cold response. Retrying the original prompt then reused all 8,192 positions and returned the reference first token in 12.2 ms end to end.

On an 8,192-token greedy prompt followed by a logprobs request, the previous release recomputed the last position and returned four of the cold run's top five candidates. With the output buffers, a sampled replay of the parent after a one-token extension reused all 8,192 positions in 7.14 ms end to end. All five candidate tokens and their logprobs matched an independent cold run exactly. The extension also reused all 8,193 positions on its scored replay and matched the cold run's second output distribution for the top five. The full greedy cold answer kept all 152 reference token IDs at 2,246.10 prefill and 118.71 decode tok/s (31 speculative rounds, 120 of 214 proposed tokens accepted).

The wait-policy comparison used the same cold prompt, a single streamed response per configuration and the serving container's cgroup CPU time. With polling throughout, CPU time before the first streamed token was 362.9 ms and the whole request used 1.642 CPU seconds. With events for compact prefill, those figures were 5.2 ms and 1.285 CPU seconds. Both requests took 4.921 seconds end to end. Prefill/decode throughput was 2,249.23/118.53 tok/s with polling and 2,248.50/118.55 tok/s with prefill events. The 152 output IDs, 31 speculative rounds and 120 accepted proposals matched. Event waits throughout decode measured 116.16 tok/s, and sleeping for part of each verification measured 118.34 tok/s.

A scored one-token retry between the cold prompt and the follow-up reused all 8,192 target positions. The subsequent follow-up reused 2,011 of the first 2,048 draft KV rows and projected the 37 new rows. The 152 cold and 144 follow-up output tokens matched the independent cold references. On that single trace, the previous and updated binaries reached 2,250.22 and 2,250.99 prefill tok/s and 118.35 and 118.48 decode tok/s on the cold prompt. Follow-up decode went from 144.43 to 146.75 tok/s, and follow-up end-to-end latency went from 1.131 to 1.115 seconds.

Each of the two prompt checkpoints retains its DFlash2 candidate tables in host memory for the first 2,048 generated positions. On a replay the worker checks the committed tokens and draft length at each round. The worker applies the request's current stop IDs to the candidate path before target verification. Changing the stop IDs clears prior rejection hints. The worker installs draft KV only when it needs to run the proposer again. The service log counts cached and newly built tables separately from the KV rows reused in the first installed draft window.

In one 8K MATH-500 session at temperature 1 and top-p 0.9, a one-token follow-up extended the prompt by 37 positions. Returning to the parent with top-three logprobs reused all 33 candidate tables and skipped draft KV installation. The target still verified 199 proposals in 35 rounds. Parent decode increased from 90.81 to 98.95 tok/s. Both versions returned the same 156 tokens and logprobs. Reducing the next replay to 24 output tokens reused four tables, built two and reused 2,029 of 2,048 rows when the proposer resumed. The 24 tokens and logprobs also matched. Cold prefill/decode measured 2,244.50/104.49 tok/s before and 2,242.22/104.25 tok/s after. [Paired session results](../benchmarks/inkling-2-mini_parent_replay.json)

### Editing the end of a long prompt

In a single 32,768-token session, the MATH-500 #133 question first asked for the largest angle and was then edited to ask for the smallest. The prompts shared 32,752 token IDs. The previous build recomputed all 32,768 positions. The chunk checkpoint reused 24,576 and computed the final 8,192. Edited prefill time fell from 16.29 to 4.53 seconds and end-to-end latency fell from 18.50 to 6.73 seconds. Both builds answered 120° on the first request and 60° on the edit. All 184 edited output tokens and their reported top-three logprobs matched. The original cold request measured 2,017.96 prefill and 110.17 decode tok/s on the new build. A separate one-token retry of the 8K version reused the complete 8,192-position boundary after an 8,193-token admission and matched the independent first-row logprobs. [Long edit and exact-boundary measurements](../benchmarks/inkling-2-mini_chunk_checkpoint.json)

### Fixed-seed sampling on an exact prompt replay

Each checkpoint can also remember the first rejection in a verified proposal for greedy or explicitly seeded draws. The next request must have matching sampler settings, committed tokens, proposal and stop conditions to reuse that rejection. The worker shortens the verification block while preserving its row group and 64-key KV partition. The target draws the correction from the last matching position and the worker compares that bonus with the first omitted proposal to update the next retry. Changing the sampling rules clears the rejection hints. The DFlash2 candidate tables can still serve matching histories.

On a 32,768-token MATH-500 #133 prompt with temperature 1, top-p 0.9 and a fixed seed, a scored replay went from 95.95 to 104.12 decode tok/s. It reused all input positions and 31 candidate tables, submitted 129 proposals instead of 175, and still accepted 110 in 30 verification rounds. A second replay submitted the same 129 proposals at 104.19 tok/s. All 143 output tokens and all reported logprobs matched the previous build. Cold prefill/decode measured 2,025.73/100.39 tok/s before and 2,015.83/100.10 tok/s after. [32K replay comparison](../benchmarks/inkling-2-mini_replay_bonus.json)

### Greedy verification width on short prompts

For greedy prompts up to 8,192 input tokens, the host uses the calibrated per-width MI50 timings and the observed acceptance of earlier edges to choose how much of a fresh proposal to verify. A block with four proposals already emits a fifth token if all four match. A longer block earns an additional output only if its fifth proposal also matches. The scheduler compares the time saved by shortening the block with the estimated cost of recovering that tail. The cut preserves the verifier's row group and its 64-key KV partition. If the bonus disagrees with the first omitted proposal, the scheduler treats it as a correction before using the lattice again.

On the 8K MATH-500 #133 cold request, the verifier submitted 182 proposals, down from 214, with the same 120 accepts over 31 rounds. Decode rose from 118.46 to 124.51 tok/s. Cold prefill measured 2,250.37 and 2,242.23 tok/s respectively. The exact replay reused all 8,192 input positions and 31 candidate tables, and measured 149.97 decode tok/s compared with 149.72. All 152 output tokens matched on both builds. On GPQA-Diamond #37, a separate 170-token input, the new build answered C at 71.21 decode tok/s. The earlier quality run on another build answered C at 64.81 tok/s. [Greedy scheduling measurements](../benchmarks/inkling-2-mini_greedy_depth.json)

### Greedy output logprobs at 128K

MATH-500 question 133 used 131,072 cold input tokens and requested the top three logprobs. The earlier single-token sampler reached 1,454.23 prefill and 51.57 decode tok/s. With the full-logit DFlash2 verifier, prefill was 1,452.28 and decode was 72.12 tok/s. The verifier accepted 94 of 131 draft tokens in 28 rounds. Both runs returned 120°. The single-token and block verifiers shared the first 44 output tokens and generated 169 and 130 tokens respectively. The revised server returned the same 130 token IDs when the prompt was replayed without logprobs. Each emitted token in the scored response matched the most probable token in its reported distribution. [Request and comparison record](../benchmarks/inkling-2-mini_scored_verify.json)

On the frozen 32,768-token version of this question, the ordinary greedy endpoint with logprobs disabled reached 2,017.39 prefill and 110.22 decode tok/s. The cold request generated 150 tokens, returned 120° and accepted 114 of 180 draft tokens in 34 verification rounds.

### Logprobs during DFlash2 verification

The host draws tokens and updates penalties in token order. For a scored block it computes each selected row's log-softmax on the CPU while selecting and scoring later rows. Work stops at the correction, EOS, or bonus. The scoring workers finish before the GPU reuses the logits buffer. All GPU launches still use the same queue.

On MATH-500 #133 at 8,192 input tokens, both requests asked for the top three original logprobs. Cold greedy decode rose from 97.56 to 104.93 tok/s. Cold prefill measured 2,244.39 and 2,238.38 tok/s. Switching the same prompt to temperature 1 and top-p 0.9 reused all 8,192 input positions. Sampled decode rose from 91.60 to 99.24 tok/s. All 152 greedy and 156 sampled token IDs and their reported logprobs matched the previous build. Each timing is one request. [Paired scored requests](../benchmarks/inkling-2-mini_block_logprobs.json)

The verifier leaves its full logits in VRAM. The host first reads the first row and the greedy winner IDs, then fetches the logits through the first greedy correction or the bonus. If the host sampler accepts a proposal that greedy rejected, it reads the remaining rows from the same verification. Transfers use aligned slices of the existing staging buffer. The service logs the number of full-vocabulary rows transferred and how often sampling needed that remaining suffix.

On one 8K MATH-500 #133 chat-formatted prompt through the completions endpoint, cold greedy decoding with top-three logprobs read 151 of 213 verifier rows and measured 106.93 tok/s, up from 105.31. A temperature-1, top-p 0.9 replay reused all 8,192 input positions. It read 188 of 234 rows, continued past the greedy correction in three blocks and measured 100.24 tok/s, up from 99.36. All 152 greedy and 156 sampled output IDs and their reported logprobs matched the previous release. [Paired verifier readback measurements](../benchmarks/inkling-2-mini_verify_readback.json)

### Default temperature sampling

On the 8,192-token MATH-500 prompt, the previous single-token sampler reached 2,221.87 prefill and 22.33 decode tok/s at temperature 1. The block verifier and stable radix ordering of the full vocabulary reached 2,237.64 and 66.42 tok/s. Both runs used the same seed and answered 120°. The revised server accepted 115 of 205 proposals. Repeating the prompt with output logprobs reused all 8,192 positions and reproduced all 154 tokens. A separate 64-token continuation with top-k, top-p and min-p matched each draw reconstructed from its reported target probabilities, including 10 tokens below rank one.

The fixed-seed greedy quality check used five questions from each dataset with a 4,096-token limit. The native endpoint answered 4/5 MATH-500 and 3/5 GPQA-Diamond questions correctly. MATH-500 #154 and GPQA #100 reached the token limit before a complete boxed answer, while GPQA #42 returned C for the gold answer A. Earlier vLLM records for those same items also reached the cap or returned C respectively. [Sampling timings and per-question results](../benchmarks/inkling-2-mini_sampled.json)

For unfiltered sampling the Go sampler first checks the leading 16 tokens. It bounds the total softmax mass, accounts for rounding, and uses the ranked token only when the whole interval selects it. Tails and ambiguous boundaries use the complete ordering with the same random draw. On the recorded 8,192-token request, default decode went from 66.42 to 97.98 tok/s. Replay with the top three logprobs went from 64.91 to 93.89 tok/s and reused all 8,192 input positions. All 154 output tokens and replay logprobs matched the previous release. [Sampler timings and checks](../benchmarks/inkling-2-mini_sample_cdf.json)

For unrestricted top-k with top-p below one, the sampler bounds the total probability mass and checks where the top-p cutoff falls among the leading ranks. When both bounds select the same nucleus it draws from that exact prefix. With min-p enabled it can also use the leading ranks when all remaining weights fall below the min-p threshold. Uncertain cutoffs use the full ranking and the original random draw.

One cold 8,192-token run of MATH-500 #133 at temperature 1 and top-p 0.9 went from 73.37 to 104.65 decode tok/s. The same-session replay with top-three logprobs went from 70.92 to 98.64 tok/s and hit all 8,192 target positions and all 2,048 first-window draft rows. Both versions answered 120° with identical output tokens and replay logprobs across all 156 positions. [Paired nucleus sampling results](../benchmarks/inkling-2-mini_nucleus.json)

When the verifier reports the raw winner for a sampled row, the host uses its score to set a cutoff before scanning the vocabulary. It keeps up to 64 candidate scores above the cutoff, orders them with ties in token-ID order, and bounds the total weight below the cutoff. If the bounds determine the draw or nucleus, it uses that result. Dense rows and ambiguous cutoffs use the previous sampler with the same random draw. Rows with modified logits or a missing winner keep their existing sampling path.

On one paired 8K MATH-500 #133 request, default temperature-1 decode measured 97.74 and 98.91 tok/s before and after the change. A same-session top-p 0.9 replay with three logprobs measured 98.93 and 99.66 tok/s and reused the entire prompt. All 154 cold and 156 replay token IDs matched, as did every replay logprob. Cold prefill measured 2,244.83 and 2,242.91 tok/s. [Verifier-winner sampling comparison](../benchmarks/inkling-2-mini_verifier_winner.json)

### Penalties and minimum output length

One cold 8,192-token MATH-500 #133 request used greedy sampling, repetition penalty 1.01, frequency penalty 0.025 and presence penalty 0.1. Single-token decode measured 69.52 tok/s. DFlash2 reached 111.89 tok/s and accepted 106 of 156 proposals in 30 verification rounds. Both builds returned 120°. Their outputs shared the first 10 tokens and reached natural stops at 151 and 138 tokens respectively. Cold prefill measured 2,241.51 and 2,241.55 tok/s.

A sampled replay reused all 8,192 prompt positions. It requested a 19-token minimum and strongly biased EOS. All 19 pre-stop draws were reconstructed from the original target logprobs, the committed output counts and the seeded uniform draws. EOS was selected on token 20 with an original logprob of −40.22. The scored replay measured 62.47 tok/s on the previous build and 67.57 tok/s with block verification. [Paired requests and sampling checks](../benchmarks/inkling-2-mini_penalties.json)
