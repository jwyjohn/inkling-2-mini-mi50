def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "InklingMI50ForCausalLM", "inkling.vllm_model:InklingMI50ForCausalLM"
    )
