"""Read-only causal next-token probabilities and passage surprisal."""
import torch


@torch.inference_mode()
def inspect_text(model, tokenizer, text, top_k=5):
    encoding = tokenizer.encode(text, add_special_tokens=False)
    ids = encoding.ids
    if len(ids) < 2:
        raise ValueError("Enter at least two tokens.")
    if len(ids) > min(model.config.block_size, 128):
        raise ValueError("Passage exceeds the 128-token limit.")
    model.eval()
    device = next(model.parameters()).device
    logits, _ = model(torch.tensor([ids], device=device))
    log_probs = torch.log_softmax(logits[0], dim=-1)
    scores = -log_probs[:-1].gather(
        1, torch.tensor(ids[1:], device=device).unsqueeze(1)
    ).squeeze(1)
    values, indices = torch.topk(log_probs[-1].exp(), min(top_k, log_probs.shape[-1]))
    tokens = [
        {"id": token, "text": text[start:end], "start": start, "end": end,
         "surprisal": None if i == 0 else float(scores[i - 1])}
        for i, (token, (start, end)) in enumerate(zip(ids, encoding.offsets))
    ]
    return {
        "tokens": tokens,
        "mean_surprisal": float(scores.mean()),
        "predictions": [
            {"id": int(index), "text": tokenizer.decode([int(index)], skip_special_tokens=False),
             "probability": float(value)}
            for value, index in zip(values, indices)
        ],
    }
