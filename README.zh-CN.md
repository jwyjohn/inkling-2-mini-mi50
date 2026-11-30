[English](README.md) | [简体中文](README.zh-CN.md)

# inkling-2-mini-mi50

在一张 32 GiB AMD Instinct MI50（gfx906）上运行 Inkling-2-Mini 的单流文本推理服务。静态 Go 程序通过 Linux amdgpu/KFD 驱动直接调度预编译的 HIP megakernel。目标模型使用 W8A8 量化，FP16 DFlash2 草稿模型提出候选 token，再由目标模型验证。Docker 镜像包含服务程序，权重与分词器从宿主机只读挂载。

发布版支持 **131,328 个 token 的总上下文**，输入和输出共享这个额度。若输入为 131,072 个 token，最多还可生成 256 个。HTTP 接口支持文本补全、流式对话、工具调用和多轮对话前缀缓存。

| 冷请求输入长度 | Prefill（token/s） | Decode（token/s） | 贪心解码请求 |
| ---: | ---: | ---: | --- |
| 8,192 | 2,242.23 | 124.51 | 输出 152 个 token |
| 32,768 | 2,017.39 | 110.22 | 输出 150 个 token |
| 131,072 | 1,452.28 | 72.12 | 输出 130 个 token，并返回 top-3 logprobs |

每行都是早期 Go 构建在同一张卡上的单次测量。128K 的计时包含返回 logprobs 的开销。测量口径和原始记录见[评测](#评测)。

## 快速开始

准备好 KFD 模型包后，在仓库根目录执行以下命令。首次制作模型包见[模型权重](#模型权重)。如果已有本地发布归档，可以按[部署文档](docs/INKLING-DEPLOYMENT.md)直接恢复镜像和模型包。

```bash
# 1. 指向含有 plan.json 和 tensors.bin 的模型包目录。
export INKLING_MODEL_DIR="${INKLING_MODEL_DIR:-$PWD/models/kfd-channel}"
test -s "$INKLING_MODEL_DIR/plan.json" && test -s "$INKLING_MODEL_DIR/tensors.bin"

# 2. 构建服务程序和本地 Docker 镜像。
./build.sh
docker build -f cmd/inkling-2-mini/Dockerfile -t local/inkling-2-mini:go-mi50 dist

# 3. 给容器配置宿主机的 GPU 设备组，然后启动服务。
export INKLING_RENDER_GID=$(stat -c %g /dev/kfd)
export INKLING_VIDEO_GID=$(stat -c %g /dev/dri/card0)
docker compose up -d

# 4. 等待模型加载，再发送请求。
curl -fsS --retry 60 --retry-all-errors --retry-delay 2 --max-time 3 \
  -o /dev/null -w '%{http_code}\n' http://127.0.0.1:16001/health
curl -fsS http://127.0.0.1:16001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"thinkingmachines/Inkling-2-Mini","messages":[{"role":"user","content":"What is 13 + 29?"}],"temperature":0,"reasoning_effort":"none","max_tokens":128}'
```

Compose 将宿主机的 `0.0.0.0:16001` 转发到容器的 8000 端口，客户端使用 `http://<主机地址>:16001/v1`。服务接受未经身份验证的请求。如需仅在本机直接运行，在 GPU 和端口空闲时执行 `./dist/inkling-2-mini -model "$INKLING_MODEL_DIR" -listen 127.0.0.1:16001`。

## 环境要求

| 组件 | 要求 |
| --- | --- |
| GPU | 一张 32 GiB MI50，gfx906，60 个计算单元 |
| 宿主机 | Linux/amd64，已加载 amdgpu 驱动，可访问 KFD 的 `/dev/kfd` 和 DRM render 设备 |
| 容器 | Docker Engine 和 Docker Compose |
| 构建 | Go 1.27。仓库附带已编译的 gfx906 GPU 代码对象。 |
| 磁盘 | 安装后的模型包约占 27 GiB。归档和权重转换还需要额外空间。 |

## 模型权重

Go 服务读取导出的 KFD 模型包。离线导出器读取 Hugging Face 快照。发布版使用的目标模型版本是 `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`，草稿模型版本是 `4f9088ea66c21f2b99ed657d1941c306b03e84d2`。[目标模型快照](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/c9d028302cd0f035fdf8e7e91f089a4ce94d2195) · [DFlash2 快照](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

| 发布包文件 | 内容 |
| --- | --- |
| `tensors.bin` | 已排布的目标模型、草稿模型张量及执行数据，共 28,088,377,696 字节 |
| `plan.json` | 缓冲区布局、指令流和 GPU 地址重定位信息 |
| `tokenizer.json`、`tokenizer_config.json` | 词表与分词器配置 |
| `chat_template.jinja`、`generation_config.json` | 参考对话模板与生成配置 |

从上述快照制作模型包时，请在空闲的 MI50 上运行归档标签中的导出器。转换环境需要支持 gfx906 的 ROCm PyTorch、NumPy 和 safetensors。下载快照后，输出文件系统还需保有 74 GiB 可用空间，其中包括 20 GiB 预留空间。输出目录须为新目录。示例用 Hugging Face CLI 下载快照。[导出器及构建说明](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/docs/INKLING.md#prepare-the-mounted-directory-once)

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

发布包中 `tensors.bin` 的 SHA-256 为 `0127de05a2ab9ed0c513c1aa23b427524aaa99e7bcf1ec74832951cf6aa9f12f`。归档中也有全部六个文件的校验值。

## 技术路线与理由

- **单 GPU 队列。** 一个 Go worker 管理 KFD 队列，每次处理一条请求。静态可执行文件内嵌 GPU 代码对象。采用上述导出器时，Python 和 ROCm 用户态库仅用于离线转换。
- **Prefill 和 decode。** 长提示词由紧凑 prefill megakernel 分块处理，每块最多 8,192 个 token。Decode 使用常驻的目标模型 megakernel。DFlash2 每轮最多提出七个候选 token，目标模型完成块验证后，服务才提交输出。贪心解码和采样解码都支持 DFlash2。
- **单会话前缀缓存。** 引擎按 token ID 和 `cache_salt` 匹配前缀，复用 KV 和卷积状态。客户端在每一轮发送完整历史，保留此前的消息、推理内容、工具调用、工具结果和相关设置。响应中的 `usage.prompt_tokens_details.cached_tokens` 是实际复用的位置数。其他对话可能覆盖已保存的前缀。

## 接口

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health`、`GET /ping` | 就绪检查，成功时返回 HTTP 200，响应体为空 |
| `GET /v1/models` | 查询模型 ID 和 `max_model_len` |
| `POST /v1/chat/completions` | 文本对话、推理内容、工具调用及可选的 SSE 流式响应 |
| `POST /v1/completions` | 从文本或 token ID 生成补全 |
| `POST /tokenize`、`POST /detokenize` | 文本和 token ID 互转 |
| `POST /reset_prefix_cache` | 清空内存中的前缀缓存 |

**工具调用。** 在 `tools` 中声明函数。`tool_choice` 支持 `auto`、`none`、`required` 或指定函数。当 `finish_reason` 为 `tool_calls` 时，从 `message.tool_calls` 读取调用。流式模式在参数 JSON 完整后通过 `delta.tool_calls` 返回调用及其 `index`。客户端执行函数，将完整的 assistant 消息和带有对应 `tool_call_id` 的 `tool` 结果消息追加到历史，再发送下一轮。设为 `parallel_tool_calls: false` 时，每次响应最多返回一个调用。[两轮工具调用示例](docs/INKLING-DEPLOYMENT.md#check-a-function-call)

## 项目结构

| 路径 | 职责 |
| --- | --- |
| [cmd/inkling-2-mini](cmd/inkling-2-mini) | 服务入口和基于 scratch 的 Docker 镜像 |
| [internal/kfd](internal/kfd) | 设备访问、显存分配、AQL 队列和内核调度 |
| [internal/inkling](internal/inkling) | 模型包加载、prefill、decode、投机验证和会话重放 |
| [kernels/inkling](kernels/inkling) | HIP megakernel 源码及 gfx906 代码对象 |
| [internal/server](internal/server)、[internal/tokenizer](internal/tokenizer) | HTTP 接口、对话与工具调用格式、分词 |
| [compose.yaml](compose.yaml)、[docs](docs) | 容器配置、运维交接和恢复文档 |

## 评测

**性能。** 首页表格使用 MATH-500 第 133 题，均为冷缓存、单请求、DFlash2 贪心解码。Prefill 统计新计算的输入 token，decode 从首个输出 token 之后开始计数。8K 和 32K 请求未开启 logprobs；128K 请求额外返回每个位置的 top-3 logprobs。阶段目标为 prefill 2,500 token/s、decode 300 token/s。[8K 原始记录](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/benchmarks/inkling-2-mini_greedy_depth.json) · [32K 与 128K 原始记录](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/benchmarks/inkling-2-mini_scored_verify.json)

**生成质量。** 早期 Go 构建在固定种子的贪心抽查中答对了 4/5 道 MATH-500 和 3/5 道 GPQA-Diamond。两条输出达到 4,096 token 上限，另有一道 GPQA 题选错。[逐题结果](https://github.com/jwyjohn/inkling-2-mini-mi50/blob/inkling-pre-go-archive-20261130/benchmarks/inkling-2-mini_sampled.json)

**工具调用闭环。** 部署验收中，模型调用 `get_order_status` 查询订单 `ZX42`。客户端回填结果后，模型返回确认码 `PINE-847`。第二轮复用了 213 个输入 token 中的 192 个。HTTP 验收记录保存在发布归档的 `deployment-check.json` 中。[交接与归档说明](docs/INKLING-HANDOVER.md#archive)

运行 `go test ./...` 执行 Go 单元测试。线上冒烟检查可使用[两轮工具调用流程](docs/INKLING-DEPLOYMENT.md#check-a-function-call)。

## 许可证

仓库代码使用 [Unlicense](LICENSE)。目标模型和草稿模型的模型卡均标注权重采用 Apache 2.0 许可证。[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
