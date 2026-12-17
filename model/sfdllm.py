from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BertConfig,
    BertModel,
    BertTokenizer,
    GPT2Config,
    GPT2Model,
    GPT2Tokenizer,
    LlamaConfig,
    LlamaModel,
    LlamaTokenizer,
)

from .prompt import prompts


class Normalize(nn.Module):
    def __init__(self, affine=False):
        super().__init__()
        self.affine = affine

    def forward(self, x, mode="norm"):
        if mode == "norm":
            self.mean = torch.mean(x, dim=1, keepdim=True)
            self.std = torch.std(x, dim=1, keepdim=True) + 1e-5
            return (x - self.mean) / self.std
        return x


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Conv1d(1, d_model, kernel_size=patch_len, stride=stride)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.proj(x)
        return self.dropout(x.permute(0, 2, 1))


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads
        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)
        out = self._attention(target_embedding, source_embedding, value_embedding)
        return self.out_projection(out.reshape(B, L, -1))

    def _attention(self, target, source, value):
        B, L, H, E = target.shape
        scale = 1.0 / sqrt(E)
        scores = torch.einsum("blhe,she->bhls", target, source)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,she->blhe", A, value)


class SFDLLMBackbone(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.variant = getattr(configs, "variant", "full")
        self.patch_len = configs.patch_len
        self.stride = configs.p_stride
        self.sampling_rate = max(1, int(getattr(configs, "sampling_rate", 1)))
        self.num_patch = int((configs.seq_len - configs.patch_len) / configs.p_stride + 1)
        self.normalize = Normalize(affine=False)
        self.projection_dim = 256

        self.model_type = self._infer_model_type(configs)
        base_model, tokenizer, lora_target, lora_task = self._load_backbone(
            self.model_type, configs
        )
        self.tokenizer = tokenizer
        self.d_llm = self._infer_hidden_size(base_model.config)

        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token or "[PAD]"

        for param in base_model.parameters():
            param.requires_grad = False

        peft_config = LoraConfig(
            task_type=lora_task,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=lora_target,
        )
        self.model = (
            base_model if self.variant == "no_lora" else get_peft_model(base_model, peft_config)
        )
        if self.variant == "random_embeddings":
            with torch.no_grad():
                self.model.get_input_embeddings().weight.normal_(
                    0, base_model.config.initializer_range
                )
        if self.variant == "lightweight":
            self.model.requires_grad_(False)
            layer = nn.TransformerEncoderLayer(
                self.d_llm, configs.n_heads, 2 * self.d_llm, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.position = nn.Parameter(torch.randn(1, self.num_patch, self.d_llm) * 0.02)

        self.word_embedding = self.model.get_input_embeddings().weight
        self.mapping = nn.Linear(self.word_embedding.shape[0], configs.num_mapping)
        self.patch_embedding = PatchEmbedding(
            self.d_llm, configs.patch_len, configs.p_stride, configs.dropout
        )
        self.reprogramming = ReprogrammingLayer(
            self.d_llm, configs.n_heads, configs.d_keys, self.d_llm
        )

        self.dim_reduction = nn.Conv1d(self.d_llm, configs.redimension, 1)
        self.feature_projection = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(configs.redimension * self.num_patch, self.d_llm),
            nn.ReLU(),
            nn.Linear(self.d_llm, self.projection_dim),
        )
        self.text_projection = nn.Linear(self.d_llm, self.projection_dim)
        self.reconstruction_head = nn.Linear(self.d_llm, configs.patch_len)

    def _infer_model_type(self, configs):
        name = str(getattr(configs, "model_name", "")).lower()
        path = str(getattr(configs, "model_path", "")).lower()
        for key in ("bert", "llama", "gpt2", "qwen"):
            if key in name or key in path:
                return key
        raise ValueError(f"Unsupported model: {configs.model_name}")

    def _infer_hidden_size(self, config):
        for key in ("hidden_size", "n_embd", "d_model"):
            val = getattr(config, key, None)
            if val is not None:
                return int(val)
        raise ValueError("Cannot infer hidden size from model config.")

    def _load_backbone(self, model_type, configs):
        if model_type == "bert":
            cfg = BertConfig.from_pretrained(configs.model_path)
            cfg.output_hidden_states = True
            model = BertModel.from_pretrained(configs.model_path, config=cfg)
            tokenizer = BertTokenizer.from_pretrained(configs.model_path)
            return model, tokenizer, ["query", "value"], TaskType.FEATURE_EXTRACTION
        elif model_type == "llama":
            cfg = LlamaConfig.from_pretrained(configs.model_path)
            cfg.num_hidden_layers = configs.llm_layers
            cfg.output_hidden_states = True
            model = LlamaModel.from_pretrained(
                configs.model_path, config=cfg, attn_implementation="eager"
            )
            tokenizer = LlamaTokenizer.from_pretrained(configs.model_path)
            tokenizer.padding_side = "left"
            return (
                model,
                tokenizer,
                ["q_proj", "k_proj", "v_proj", "o_proj"],
                TaskType.FEATURE_EXTRACTION,
            )
        elif model_type == "qwen":
            cfg = AutoConfig.from_pretrained(configs.model_path)
            cfg.use_cache = False
            if self.variant == "random_backbone":
                model = AutoModelForCausalLM.from_config(cfg)
            else:
                dtype = (
                    torch.bfloat16
                    if getattr(configs, "use_amp", False)
                    and torch.cuda.is_available()
                    and torch.cuda.is_bf16_supported()
                    else torch.float32
                )
                model = AutoModelForCausalLM.from_pretrained(
                    configs.model_path, config=cfg, dtype=dtype
                )
            tokenizer = AutoTokenizer.from_pretrained(configs.model_path)
            tokenizer.padding_side = "left"
            return model, tokenizer, ["q_proj", "k_proj", "v_proj", "o_proj"], TaskType.CAUSAL_LM
        elif model_type == "gpt2":
            cfg = GPT2Config.from_pretrained(configs.model_path)
            cfg.output_hidden_states = True
            model = GPT2Model.from_pretrained(configs.model_path, config=cfg)
            tokenizer = GPT2Tokenizer.from_pretrained(configs.model_path)
            tokenizer.padding_side = "left"
            return model, tokenizer, ["c_attn", "c_proj"], TaskType.FEATURE_EXTRACTION
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def hidden(self, **inputs):
        # Skip the vocabulary logits. The injected attention adapters remain active.
        model = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        if self.model_type == "qwen":
            model = model.model
        return model(**inputs, return_dict=True).last_hidden_state

    def get_text_embedding(self, text_list):
        tokens = self.tokenizer(text_list, return_tensors="pt", padding=True, truncation=False).to(
            self.word_embedding.device
        )
        with torch.no_grad():
            out = self.hidden(**tokens)
            positions = torch.arange(out.size(1), device=out.device) * tokens.attention_mask
            feature = out[torch.arange(len(text_list), device=out.device), positions.amax(1)]
        return self.text_projection(feature.to(self.text_projection.weight.dtype))

    def signal_states(self, x, sampling_rates=None, num_classes=4):
        if x.ndim != 2 or x.shape[1] != self.configs.seq_len:
            raise ValueError("Expected one vibration channel with seq_len samples")
        x_norm = self.normalize(x, "norm")
        patches = self.patch_embedding(x_norm)
        word_matrix = self.word_embedding.T
        if not torch.is_autocast_enabled():
            word_matrix = word_matrix.to(self.mapping.weight.dtype)
        source_emb = self.mapping(word_matrix).T
        inputs = self.reprogramming(patches, source_emb, source_emb)
        if self.variant == "lightweight":
            inputs = inputs + self.position
        mask = torch.ones(inputs.shape[:2], device=x.device, dtype=torch.long)
        if self.variant != "no_prompt":
            rates = self.sampling_rate if sampling_rates is None else sampling_rates
            tokens = self.tokenizer(
                prompts(x, rates, num_classes), return_tensors="pt", padding=True, truncation=False
            ).to(x.device)
            prompt_emb = self.model.get_input_embeddings()(tokens.input_ids)
            inputs = torch.cat([prompt_emb, inputs], dim=1)
            mask = torch.cat([tokens.attention_mask, mask], dim=1)
        if self.variant == "lightweight":
            states = self.encoder(inputs.float(), src_key_padding_mask=~mask.bool())
        else:
            states = self.hidden(
                inputs_embeds=inputs.to(self.word_embedding.dtype), attention_mask=mask
            )
        return states[:, -self.num_patch :, :].float(), x_norm

    def encode_signal(self, x, sampling_rates=None, num_classes=4):
        llm_out_patch, x_norm = self.signal_states(x, sampling_rates, num_classes)
        feat_reduced = (
            self.dim_reduction(llm_out_patch.permute(0, 2, 1).contiguous())
            .permute(0, 2, 1)
            .contiguous()
        )
        signal_emb = self.feature_projection(feat_reduced)
        rec_patches = self.reconstruction_head(llm_out_patch)

        return signal_emb, rec_patches, x_norm


class SemanticFaultAligner(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.backbone = SFDLLMBackbone(configs)
        self.register_buffer(
            "temperature", torch.tensor(float(getattr(configs, "temperature", 0.07)))
        )
        self.lambda_rec = getattr(configs, "lambda_rec", 0.1)
        if self.temperature <= 0 or self.lambda_rec < 0:
            raise ValueError("Invalid temperature or loss weight")
        self.variant = self.backbone.variant
        if self.variant == "learnable":
            self.prototypes = nn.Parameter(torch.randn(configs.num_classes, 256) * 0.02)
        if self.variant == "no_semantic":
            self.classifier = nn.Linear(256, configs.num_classes)

    def _patchify(self, x, patch_len, stride):
        return x.unsqueeze(1).unfold(dimension=-1, size=patch_len, step=stride).squeeze(1)

    def scores(self, signal_emb, descriptions):
        if self.variant == "no_semantic":
            return self.classifier(signal_emb)[:, : len(descriptions)]
        text = (
            self.prototypes[: len(descriptions)]
            if self.variant == "learnable"
            else self.backbone.get_text_embedding(descriptions)
        )
        return F.normalize(signal_emb, dim=1) @ F.normalize(text, dim=1).T / self.temperature

    def forward(self, x, text_descriptions, labels=None, sampling_rates=None):
        signal, rec, x_norm = self.backbone.encode_signal(x, sampling_rates, len(text_descriptions))
        logits = self.scores(signal, text_descriptions)
        ce = F.cross_entropy(logits, labels) if labels is not None else logits.new_zeros(())
        target = self._patchify(x_norm, self.backbone.patch_len, self.backbone.stride)
        if target.shape != rec.shape:
            raise ValueError("Patch alignment mismatch")
        mse = F.mse_loss(rec, target)
        return ce + self.lambda_rec * mse if self.lambda_rec else ce, logits, mse

    @torch.no_grad()
    def predict(self, x, candidate_descriptions, sampling_rates=None):
        self.eval()
        signal, _, _ = self.backbone.encode_signal(x, sampling_rates, len(candidate_descriptions))
        logits = self.scores(signal, candidate_descriptions)
        return logits.argmax(
            1
        ), logits if self.variant == "no_semantic" else logits * self.temperature
