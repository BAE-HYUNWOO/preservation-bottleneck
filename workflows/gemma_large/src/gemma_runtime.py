from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    Gemma3ForConditionalGeneration
)

ROOT = Path("/root/autodl-tmp/preservation-bottleneck")
MODEL_PATH = ROOT / "models/Gemma-3-12B-it"

N_LAYERS = 48
HIDDEN_SIZE = 3840
SUFFIX_IDS = (106, 107, 105, 4368, 107)
N_POSITIONS = 8
MAX_NEW_TOKENS = 64
MAX_BATCH_SIZE = 512

SCOPES = {
    "T1": (7,),
    "Q1+T": tuple(range(2, 8)),
    "Q3+T": tuple(range(8))
}


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        use_fast=True
    )

    assert tok.is_fast
    assert tok.pad_token_id is not None

    tok.padding_side = "left"
    return tok


def load_model():
    assert torch.cuda.is_available(), "GPU required"
    assert torch.cuda.is_bf16_supported()

    model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa"
    )

    model.eval()

    cfg = model.config.text_config

    assert cfg.num_hidden_layers == N_LAYERS
    assert cfg.hidden_size == HIDDEN_SIZE
    assert len(get_layers(model)) == N_LAYERS

    return model


def get_layers(model):
    return model.model.language_model.layers


def encode_prompt(tok, content):
    ids = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True
    )

    assert len(ids) >= N_POSITIONS
    assert tuple(ids[-5:]) == SUFFIX_IDS

    return list(ids)


def make_batch(tok, sequences, device):
    assert sequences

    batch = tok.pad(
        [{"input_ids": ids} for ids in sequences],
        padding=True,
        return_attention_mask=True,
        return_tensors="pt"
    )

    assert torch.all(batch["attention_mask"][:, -8:] == 1)

    return {
        k: v.to(device)
        for k, v in batch.items()
    }


class ActivationCapture:
    def __init__(self, model):
        self.model = model
        self.layers = get_layers(model)
        self.handles = []
        self.values = {}

    def _hook(self, index):
        def capture(module, args, output):
            if index in self.values:
                return

            h = output[0] if isinstance(output, tuple) else output

            assert h.ndim == 3
            assert h.shape[-1] == HIDDEN_SIZE
            assert h.shape[1] >= N_POSITIONS

            self.values[index] = (
                h[:, -N_POSITIONS:, :]
                .detach()
                .to(device="cpu", dtype=torch.bfloat16)
                .contiguous()
            )

        return capture

    def __enter__(self):
        self.values.clear()

        try:
            for i, layer in enumerate(self.layers):
                self.handles.append(
                    layer.register_forward_hook(self._hook(i))
                )
        except Exception:
            self.close()
            raise

        return self

    def close(self):
        for handle in self.handles:
            handle.remove()

        self.handles.clear()

    def __exit__(self, *args):
        self.close()

    def tensor(self):
        assert len(self.values) == N_LAYERS

        result = torch.stack(
            [self.values[i] for i in range(N_LAYERS)],
            dim=1
        )

        assert result.shape[1:] == (
            N_LAYERS, N_POSITIONS, HIDDEN_SIZE
        )
        assert torch.isfinite(result).all()

        return result


@torch.inference_mode()
def generate_with_activations(model, tok, sequences):
    device = model.get_input_embeddings().weight.device
    batch = make_batch(tok, sequences, device)
    width = batch["input_ids"].shape[1]

    with ActivationCapture(model) as capture:
        generated = model.generate(
            **batch,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=False,
            output_hidden_states=False,
            output_scores=False
        )

        activations = capture.tensor()

    new_ids = generated[:, width:].cpu()

    answers = tok.batch_decode(
        new_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return {
        "answers": answers,
        "generated_ids": new_ids,
        "hidden_states": activations
    }


def pack_activations(h):
    assert h.dtype == torch.bfloat16
    assert torch.isfinite(h).all()
    return h.detach().cpu().contiguous().view(torch.uint16).numpy()


def unpack_activations(array):
    import numpy as np

    assert array.dtype == np.uint16

    return torch.from_numpy(
        np.ascontiguousarray(array)
    ).view(torch.bfloat16).float()
