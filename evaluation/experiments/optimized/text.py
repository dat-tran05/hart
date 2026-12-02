"""Cache the causal Qwen system prefix across captions in a resident inference worker."""
import torch

from hart.utils import encode_prompts, llm_system_prompt
from hart.utils.tools import tokenize_fn


class PrefixEncoder:
    """One immutable eval-mode Qwen2 checkpoint and tokenizer, owned by the caller."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.prefix = None
        self.prefix_length = 0

    def __call__(self, prompts, model, tokenizer, max_length, system_prompt, use_system):
        if not (model is self.model and tokenizer is self.tokenizer
                and getattr(model.config, "model_type", None) == "qwen2"
                and not model.training and torch.is_inference_mode_enabled()
                and model.device.type == "mps" and model.dtype == torch.float16
                and torch.is_autocast_enabled("mps")
                and torch.get_autocast_dtype("mps") == torch.float16
                and len(prompts) == 1 and max_length == 300
                and use_system and system_prompt == llm_system_prompt):
            return encode_prompts(prompts, model, tokenizer, max_length, system_prompt, use_system)

        ids = torch.stack(tokenize_fn(prompts, tokenizer, max_length, "max_length")).to(model.device)
        mask = ids != tokenizer.pad_token_id
        if self.prefix is None:
            prefix_ids = tokenize_fn([system_prompt], tokenizer, max_length, "longest")[0]
            self.prefix_length = len(prefix_ids)
            prefix_ids = prefix_ids.unsqueeze(0).to(model.device)
            prefix_mask = torch.ones_like(prefix_ids, dtype=torch.bool)
            state = model(prefix_ids, attention_mask=prefix_mask, use_cache=True).past_key_values
            # This release converts a legacy tuple to a fresh DynamicCache on every call.
            # Never share a mutable cache between different captions.
            self.prefix = state if isinstance(state, tuple) else False
        if self.prefix is False:
            return encode_prompts(prompts, model, tokenizer, max_length, system_prompt, use_system)

        prefix_mask = torch.ones_like(mask[:, :self.prefix_length])
        attention_mask = torch.cat((prefix_mask, mask), dim=1)
        hidden = model(ids, attention_mask=attention_mask, past_key_values=self.prefix,
                       use_cache=True, output_hidden_states=False).last_hidden_state
        return ids, mask, mask.cumsum(dim=1) - 1, hidden.float()
