import json
import shutil
import sys
from pathlib import Path

source, dest = map(Path, sys.argv[1:])
text = json.loads((source / "config.json").read_text())["text_config"]
text.update(
    architectures=["InklingMI50ForCausalLM"],
    model_type="inkling_mi50",
    auto_map={"AutoConfig": "configuration_inkling_mi50.InklingMI50Config"},
    vocab_size=text["unpadded_vocab_size"],
    max_position_embeddings=text["model_max_length"],
    dtype="float16",
    eos_token_id=200006,
    pad_token_id=199999,
    tie_word_embeddings=False,
)
(dest / "config.json").write_text(json.dumps(text, indent=2))
shutil.copy(Path(__file__).with_name("configuration_inkling_mi50.py"), dest)
for name in [
    "README.md",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
]:
    shutil.copy(source / name, dest)
