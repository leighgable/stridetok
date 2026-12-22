
import json
import os
from pathlib import Path

from boundlessbpe import FasterHalfDirectRegexTokenizer, FasterRegexInference
from datasets import load_dataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer

TOTAL_VOCAB_SIZE = 65_536
NUM_SPECIAL_TOKENS = 256
BASE_VOCAB_SIZE = TOTAL_VOCAB_SIZE - NUM_SPECIAL_TOKENS  # 65,280

TAU = 0.9

CUSTOM_BOUNDLESS_PATTERN = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)"""       # English contractions
    r"""|(?-i:\\[a-zA-Z]+)"""                # LaTeX commands (\frac, \alpha, \begin)
    r"""|(?-i:[a-z]+|[A-Z][a-z]+|[A-Z]+)"""  # Words & camelCase splits
    r"""|\p{N}"""                             # Single digits (crucial for math & code)
    r"""| {2,8}"""                            # Indentation runs (Python/YAML)
    r"""|[^\s\p{L}\p{N}\\]+"""                # Code operators & punctuation runs
    r"""|\r?\n"""                             # Explicit newlines
    r"""|\s"""                                # Single spaces / tabs
)

CORPUS_JSONL = "data/multidomain_corpus.jsonl"
MODEL_PREFIX = "models/boundless_64k"
HF_EXPORT_DIR = "hf_boundless_64k"

def build_special_tokens(start_id: int = BASE_VOCAB_SIZE) -> dict[str, int]:
    core_chat = [
        "<|endoftext|>", "<|pad|>", "<|bos|>", "<|eos|>",
        "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>",
        "<|unk|>", "<|sep|>", "<|cls|>", "<|mask|>",
        "<|core_reserved_0|>", "<|core_reserved_1|>", "<|core_reserved_2|>",
    ]  # 16

    code_tools = [
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|file_sep|>", "<|repo_name|>",
        "<|tool_call|>", "<|tool_call_end|>", "<|tool_response|>", "<|tool_response_end|>",
    ] + [f"<|code_reserved_{i}|>" for i in range(6)]  # 16

    multimodal = [
        "<|image_start|>", "<|image_end|>", "<|image_pad|>", "<|image_break|>", "<|imageGrid|>",
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<|audio_break|>",
        "<|video_start|>", "<|video_end|>", "<|video_pad|>",
    ] + [f"<|mm_reserved_{i}|>" for i in range(20)]  # 32

    rl_reasoning = [
        "<|think_start|>", "<|think_end|>", "<|step|>", "<|verify|>", "<|backtrack|>",
        "<|reward|>", "<|advantage|>", "<|value|>", "<|policy_ref|>",
    ] + [f"<|rl_reserved_{i}|>" for i in range(23)]  # 32

    buffer_tokens = [f"<|reserved_{i}|>" for i in range(160)]  # 160

    all_specials = core_chat + code_tools + multimodal + rl_reasoning + buffer_tokens
    assert len(all_specials) == NUM_SPECIAL_TOKENS, f"Expected 256, got {len(all_specials)}"
    return {tok: start_id + idx for idx, tok in enumerate(all_specials)}

def prepare_training_jsonl(
    out_path: str,
    total_docs: int = 120_000,
    max_chars_per_doc: int = 8_000,
) -> int:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(out_path):
        print(f"[Data] Found existing corpus at {out_path}, skipping download.")
        with open(out_path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)

    n_en = int(total_docs * 0.40)
    n_code = int(total_docs * 0.45)
    n_latex = total_docs - n_en - n_code

    print(f"[Data] Streaming {total_docs:,} docs (EN={n_en:,}, Code={n_code:,}, LaTeX={n_latex:,})...")

    en_stream = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))

    code_stream = iter(load_dataset("bigcode/starcoderdata", split="train", streaming=True))

    latex_stream = iter(load_dataset("EleutherAI/proof-pile-2", name="arxiv", split="train", streaming=True))

    written = 0
    with open(out_path, "w", encoding="utf-8") as out_f:
        for stream, count, key, label in [
            (en_stream, n_en, "text", "English"),
            (code_stream, n_code, "content", "Code"),
            (latex_stream, n_latex, "text", "LaTeX"),
        ]:
            for _ in tqdm(range(count), desc=f"Sampling {label}"):
                try:
                    row = next(stream)
                    txt = row.get(key, "")
                    if txt and len(txt.strip()) > 50:
                        out_f.write(json.dumps({"text": txt[:max_chars_per_doc]}, ensure_ascii=False) + "\n")
                        written += 1
                except StopIteration:
                    break

    print(f"[Data] Wrote {written:,} documents to {out_path}")
    return written

def train_boundless_bpe(corpus_path: str, num_lines: int) -> str:
    Path(MODEL_PREFIX).parent.mkdir(parents=True, exist_ok=True)
    model_file = f"{MODEL_PREFIX}.model"

    print(f"[Train] Initializing FasterHalfDirectRegexTokenizer (target base vocab={BASE_VOCAB_SIZE}, tau={TAU})...")
    trainer = FasterHalfDirectRegexTokenizer(tau=TAU, pattern=CUSTOM_BOUNDLESS_PATTERN)

    trainer.train(
        filepath=corpus_path,
        outprefix=MODEL_PREFIX,
        num_lines=num_lines,
        vocab_size=BASE_VOCAB_SIZE,
        recalc=1000,
    )

    special_map = build_special_tokens(start_id=len(trainer.vocab))
    trainer.register_special_tokens(special_map)
    trainer.save(model_file)

    assert len(trainer.vocab) == TOTAL_VOCAB_SIZE, f"Vocab mismatch: {len(trainer.vocab)}"
    print(f"[Train] Saved complete {len(trainer.vocab)}-token BoundlessBPE model to {model_file}")
    return model_file

def train_boundless_bpe(corpus_path: str, num_lines: int) -> str:
    Path(MODEL_PREFIX).parent.mkdir(parents=True, exist_ok=True)
    model_file = f"{MODEL_PREFIX}.model"

    print(f"[Train] Initializing FasterHalfDirectRegexTokenizer (target base vocab={BASE_VOCAB_SIZE}, tau={TAU})...")
    trainer = FasterHalfDirectRegexTokenizer(tau=TAU, pattern=CUSTOM_BOUNDLESS_PATTERN)

    trainer.train(
        filepath=corpus_path,
        outprefix=MODEL_PREFIX,
        num_lines=num_lines,
        vocab_size=BASE_VOCAB_SIZE,
        recalc=1000,
    )

    special_map = build_special_tokens(start_id=len(trainer.vocab))
    trainer.register_special_tokens(special_map)
    trainer.save(model_file)

    assert len(trainer.vocab) == TOTAL_VOCAB_SIZE, f"Vocab mismatch: {len(trainer.vocab)}"
    print(f"[Train] Saved complete {len(trainer.vocab)}-token BoundlessBPE model to {model_file}")
    return model_file

class BoundlessBPEHFTokenizer(PreTrainedTokenizer):
    """wrapper around BoundlessBPE's FasterRegexInference"""

    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        model_file: str,
        bos_token: str = "<|bos|>",
        eos_token: str = "<|eos|>",
        unk_token: str = "<|unk|>",
        pad_token: str = "<|pad|>",
        sep_token: str = "<|sep|>",
        cls_token: str = "<|cls|>",
        mask_token: str = "<|mask|>",
        **kwargs,
    ):
        self.model_file = str(model_file)
        self._engine = FasterRegexInference()
        self._engine.load(self.model_file)

        special_map = build_special_tokens(start_id=BASE_VOCAB_SIZE)
        self._engine.register_special_tokens(list(special_map.keys()))
        self._special_to_id = special_map
        self._id_to_special = {v: k for k, v in special_map.items()}

        # byte-level string vocabulary
        self._vocab: dict[str, int] = {}
        for idx, byte_seq in self._engine.vocab.items():
            if idx in self._id_to_special:
                self._vocab[self._id_to_special[idx]] = idx
            else:
                self._vocab[byte_seq.decode("utf-8", errors="replace")] = idx
        self._ids_to_tokens = {v: k for k, v in self._vocab.items()}

        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            sep_token=sep_token,
            cls_token=cls_token,
            mask_token=mask_token,
            additional_special_tokens=[
                t for t in special_map.keys()
                if t not in {bos_token, eos_token, unk_token, pad_token, sep_token, cls_token, mask_token}
            ],
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return TOTAL_VOCAB_SIZE

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        ids = self._engine.encode(text, allowed_special="all")
        return [self._ids_to_tokens[i] for i in ids]

    def _convert_token_to_id(self, token: str) -> int:
        if token in self._special_to_id:
            return self._special_to_id[token]
        return self._vocab.get(token, self._special_to_id["<|unk|>"])

    def _convert_id_to_token(self, index: int) -> str:
        return self._ids_to_tokens.get(index, "<|unk|>")

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        ids = [self._convert_token_to_id(t) for t in tokens]
        return self._engine.decode(ids)

    def _encode_plus(self, text, **kwargs):
        # Fast path bypassing string round-trip for exact byte-level fidelity
        if isinstance(text, str):
            ids = self._engine.encode(text, allowed_special="all")
            if kwargs.get("add_special_tokens", True) and self.bos_token_id is not None:
                ids = [self.bos_token_id] + ids
            return self.prepare_for_model(ids, **kwargs)
        return super()._encode_plus(text, **kwargs)

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        os.makedirs(save_directory, exist_ok=True)
        dest = os.path.join(save_directory, f"{filename_prefix + '-' if filename_prefix else ''}boundless.model")
        if os.path.abspath(self.model_file) != os.path.abspath(dest):
            import shutil
            shutil.copyfile(self.model_file, dest)
        return (dest,)

if __name__ == "__main__":
    num_docs = prepare_training_jsonl(CORPUS_JSONL, total_docs=120_000)
    model_path = train_boundless_bpe(CORPUS_JSONL, num_lines=num_docs)
    hf_tok = BoundlessBPEHFTokenizer(model_file=model_path)
    hf_tok.save_pretrained(HF_EXPORT_DIR)
    # sanity check!!!
    sample = (
    "<|system|>You are a multimodal reasoning assistant.<|im_end|>\n"
    "<|user|><|image_start|><|image_pad|><|image_end|>\n"
    "Solve $\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$ and write Python code.<|im_end|>\n"
    "<|assistant|><|think_start|>Compute Gaussian integral.<|think_end|>\n"
    "def gaussian_integral() -> float:\n"
    "    return 0.88622692545\n<|endoftext|>"
    )
    encoded = hf_tok.encode(sample, add_special_tokens=False)
    decoded = hf_tok.decode(encoded)
    assert decoded == sample, f"Round-trip mismatch!\nExpected: {sample}\nGot: {decoded}"
    print(f"\n[Success] Total vocab size: {len(hf_tok)}")
    print(f"[Success] Sample compressed from {len(sample.encode('utf-8'))} bytes -> {len(encoded)} tokens "
    f"({len(sample.encode('utf-8')) / len(encoded):.2f} bytes/token)")
