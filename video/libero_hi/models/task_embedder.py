"""Compute frozen language embeddings for LIBERO task descriptions."""

import torch

EMBEDDING_DIMS = {
    'clip': 512,
    'bert': 768,
    't5': 768,      # T5-base encoder
    'siglip': 768,  # SigLIP base text encoder
    'siglip2': 768, # SigLIP2 base text encoder
    'gemma': 2304,  # Gemma-2-2b hidden size
    # 'task_id': dim is num_tasks (one-hot); resolved at compute time.
}


@torch.no_grad()
def compute_task_embeddings(descriptions, format, device='cpu'):
    """Compute frozen embeddings from a list of task description strings.

    Args:
        descriptions: list of str, one per task
        format: 'clip', 'bert', 't5', or 'gemma'
        device: torch device for computation

    Returns:
        Tensor of shape (num_tasks, embed_dim)
    """
    if format == 'task_id':
        # One-hot 90-way (or N-way) discrete task ID. Pure lookup baseline:
        # the policy receives no language signal whatsoever, only the
        # ordinal task index — followed by the same task_proj MLP that
        # T5/CLIP/etc go through. Used as a control to test whether the
        # demo-conditioned model's gain over language is "really" just
        # richer conditioning vs literal demo content.
        n = len(descriptions)
        return torch.eye(n, dtype=torch.float32)

    if format == 'clip':
        from transformers import CLIPTokenizer, CLIPTextModel
        tokenizer = CLIPTokenizer.from_pretrained(
            'openai/clip-vit-base-patch32')
        model = CLIPTextModel.from_pretrained(
            'openai/clip-vit-base-patch32').to(device).eval()
        tokens = tokenizer(descriptions, padding=True, truncation=True,
                           return_tensors='pt').to(device)
        embeddings = model(**tokens).pooler_output  # (N, 512)
    elif format == 'bert':
        from transformers import BertTokenizer, BertModel
        tokenizer = BertTokenizer.from_pretrained('bert-base-cased')
        model = BertModel.from_pretrained(
            'bert-base-cased').to(device).eval()
        tokens = tokenizer(descriptions, padding=True, truncation=True,
                           return_tensors='pt').to(device)
        embeddings = model(**tokens).pooler_output  # (N, 768)
    elif format == 't5':
        from transformers import T5Tokenizer, T5EncoderModel
        tokenizer = T5Tokenizer.from_pretrained('google-t5/t5-base')
        model = T5EncoderModel.from_pretrained(
            'google-t5/t5-base').to(device).eval()
        tokens = tokenizer(descriptions, padding=True, truncation=True,
                           return_tensors='pt').to(device)
        hidden = model(**tokens).last_hidden_state  # (N, seq_len, 768)
        # Mean-pool over non-padding tokens
        mask = tokens['attention_mask'].unsqueeze(-1).float()  # (N, seq_len, 1)
        embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # (N, 768)
    elif format == 'siglip':
        from transformers import SiglipTokenizer, SiglipModel
        tokenizer = SiglipTokenizer.from_pretrained(
            'google/siglip-base-patch16-256')
        model = SiglipModel.from_pretrained(
            'google/siglip-base-patch16-256').to(device).eval()
        tokens = tokenizer(descriptions, padding='max_length', truncation=True,
                           return_tensors='pt').to(device)
        embeddings = model.text_model(**tokens).pooler_output  # (N, 768)
    elif format == 'siglip2':
        from transformers import Siglip2Model, AutoProcessor
        processor = AutoProcessor.from_pretrained(
            'google/siglip2-base-patch16-naflex')
        model = Siglip2Model.from_pretrained(
            'google/siglip2-base-patch16-naflex').to(device).eval()
        tokens = processor(text=descriptions, padding=True, truncation=True,
                           return_tensors='pt').to(device)
        text_inputs = {k: v for k, v in tokens.items() if 'pixel' not in k}
        embeddings = model.text_model(**text_inputs).pooler_output  # (N, 768)
    elif format == 'gemma':
        from transformers import AutoTokenizer, AutoModel
        model_name = 'google/gemma-2-2b'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.float16).to(device).eval()
        tokens = tokenizer(descriptions, padding=True, truncation=True,
                           return_tensors='pt').to(device)
        hidden = model(**tokens).last_hidden_state  # (N, seq_len, 2304)
        # Mean-pool over non-padding tokens
        mask = tokens['attention_mask'].unsqueeze(-1).float()  # (N, seq_len, 1)
        embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # (N, 2304)
    else:
        raise ValueError(f"Unknown embedding format: {format}")

    return embeddings.float().cpu()
