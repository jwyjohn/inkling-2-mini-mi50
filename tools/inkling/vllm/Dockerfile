FROM local/lfm3-gfx906:v2-slim AS runtime
RUN rm -rf /models/LFM3-1.7B

# Flatten the runtime to leave the reference model out of every release layer.
FROM scratch
COPY --from=runtime / /
ENV PATH=/opt/gfx906/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VIRTUAL_ENV=/opt/gfx906 PYTHONPATH=/opt:/app/vllm TMPDIR=/tmp \
    HF_HOME=/root/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    ROCM_PATH=/opt/rocm ROCBLAS_TENSILE_LIBPATH=/opt/gfx906-tensile \
    HIP_VISIBLE_DEVICES=0 PYTORCH_ROCM_ARCH=gfx906 VLLM_TARGET_DEVICE=rocm \
    VLLM_USE_V2_MODEL_RUNNER=0 GFX906_FA_LEGACY=1 VLLM_SERVER_DEV_MODE=0 \
    LFM3_MEGAKERNEL=0 LFM3_APC=0 LFM3_FUSED_PREFILL=0
WORKDIR /app/vllm
RUN --mount=type=bind,source=tools/inkling/vllm/patch_runner.py,target=/tmp/patch_runner.py \
    python3 /tmp/patch_runner.py
COPY tools/inkling/inkling/*.py /opt/inkling/
COPY tools/inkling/vllm/inkling_mi50-0.1.dist-info /opt/inkling_mi50-0.1.dist-info
COPY tools/inkling/vllm/lib/*.so /opt/inkling/
RUN --mount=type=bind,source=tools/inkling/release-libraries.sha256,target=/tmp/release-libraries.sha256 \
    --mount=type=bind,source=kernels/inkling,target=/tmp/kernels \
    cd /opt/inkling && sha256sum -c /tmp/release-libraries.sha256 && python3 - <<'PYCODE'
from pathlib import Path
for name in ("libinkling", "libinkling_prefill"):
    device = Path("/tmp/kernels", name + ".co").read_bytes()
    if not device or Path(name + ".so").read_bytes().count(device) != 1:
        raise SystemExit(f"{name}.co differs from the embedded HIP code object")
PYCODE
COPY tools/inkling/pack.py tools/inkling/pack_verify.py tools/inkling/metadata.py tools/inkling/configuration_inkling_mi50.py /opt/inkling-pack/
EXPOSE 8000
ENV VLLM_PLUGINS=inkling_mi50 LFM3_DECODE=0
ENTRYPOINT ["vllm","serve"]
CMD ["/models/Inkling-2-Mini-MI50","--served-model-name","thinkingmachines/Inkling-2-Mini","--trust-remote-code","--dtype","half","--max-model-len","131328","--max-num-seqs","1","--max-num-batched-tokens","8192","--enforce-eager","--enable-prefix-caching","--enable-prompt-tokens-details","--enable-chunked-prefill","--no-async-scheduling","--gpu-memory-utilization","0.98","--host","0.0.0.0","--speculative-config","{\"method\":\"custom_class\",\"model\":\"inkling.dflash.DFlashProposer\",\"num_speculative_tokens\":7}"]
