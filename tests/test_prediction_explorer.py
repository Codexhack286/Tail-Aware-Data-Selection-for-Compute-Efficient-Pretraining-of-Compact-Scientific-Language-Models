import math

import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import Tokenizer

from demo.server import app
from model import GPT, GPTConfig


def test_prediction_scores_match_causal_logits():
    from prediction_explorer import inspect_text

    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    model = GPT(GPTConfig(vocab_size=tok.get_vocab_size(), block_size=64,
                          n_layer=1, n_head=2, n_embd=16))
    model.eval()
    text = "Scientific models predict rare topics."
    result = inspect_text(model, tok, text, top_k=5)
    ids = tok.encode(text).ids
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
        expected = -torch.log_softmax(logits[0, :-1], -1).gather(
            1, torch.tensor(ids[1:]).unsqueeze(1)
        ).squeeze(1)
        next_probs = torch.softmax(logits[0, -1], -1)
    assert [x["id"] for x in result["tokens"]] == ids
    assert result["tokens"][0]["surprisal"] is None
    assert [x["surprisal"] for x in result["tokens"][1:]] == pytest.approx(expected.tolist())
    assert result["mean_surprisal"] == pytest.approx(expected.mean().item())
    assert result["predictions"][0]["probability"] == pytest.approx(next_probs.max().item())
    assert all(math.isfinite(x["surprisal"]) for x in result["tokens"][1:])


def test_prediction_endpoint_validates_empty_input():
    response = TestClient(app).post("/api/prediction-explorer", json={"text": "  ", "seed": 42})
    assert response.status_code == 422


def test_prediction_explorer_page_exists():
    response = TestClient(app).get("/")
    assert 'id="prediction_explorer"' in response.text


def test_endpoint_compares_requested_strategies(monkeypatch, tmp_path):
    from demo import server
    import shutil

    monkeypatch.setattr(server, "ROOT", tmp_path)
    (tmp_path / "tokenizer").mkdir()
    shutil.copy("tokenizer/tokenizer.json", tmp_path / "tokenizer" / "tokenizer.json")
    for name in ("quality", "diversity"):
        path = tmp_path / "runs" / name / "seed42"
        path.mkdir(parents=True)
        (path / "ckpt_best.pt").touch()
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    model = GPT(GPTConfig(vocab_size=tok.get_vocab_size(), block_size=128,
                          n_layer=1, n_head=2, n_embd=16))
    monkeypatch.setattr(GPT, "from_checkpoint", lambda *args, **kwargs: (model, {}))
    response = TestClient(app).post("/api/prediction-explorer", json={
        "text": "Scientific models predict rare topics.", "seed": 42,
        "strategy": "quality", "comparison_strategy": "diversity",
    })
    assert response.status_code == 200
    assert set(response.json()["models"]) == {"quality", "diversity"}


def test_labs_offer_more_examples_and_all_strategies():
    client = TestClient(app)
    page = client.get("/").text
    script = client.get("/prediction_explorer.js").text
    assert 'id="explorer_example"' in page
    assert 'id="explorer_comparison_strategy"' in page
    for strategy in ("random", "quality", "diversity", "tail_aware", "tail_only"):
        assert f'value="{strategy}"' in page
    assert "generation_example" in script
    assert "explorer_examples" in script
