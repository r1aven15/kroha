import numpy as np
import pytest

from kroha import fetch, recipes
from kroha.agent import Agent
from kroha.brain import NGramLM
from kroha.hashing import embed
from kroha.pq import PQ

DATA = __import__("pathlib").Path(__file__).resolve().parent.parent / "data"


def test_wrapped_lines_are_not_lost_when_chunking():
    """Переносы строк в исходнике не должны терять текст: раньше терялась половина."""
    text = "Глава.\n" + "короткая строка про сайт\n" * 40 + "1. Сделайте страницу.\n2. Проверьте её.\n"
    chunks = fetch.split_passages(text)
    joined = " ".join(chunks)
    assert joined.count("короткая строка про сайт") == 40
    assert "1. Сделайте страницу." in joined
    assert "2. Проверьте её." in joined


def test_numbered_step_survives_chunk_boundary(tmp_path):
    """Номер пункта и его текст не должны расходиться по разным кускам."""
    a = Agent(tmp_path / "kroha")
    a.learn_file("data/06_landing.txt")
    a.train()
    steps = recipes.extract_steps(a.doc_text("data/06_landing.txt"), limit=10)
    assert len(steps) == 8
    assert any(step.startswith("Выберите один акцентный цвет") for step in steps)


def test_embedding_is_normalised_and_stable():
    a = embed("квантовая связь и фотоны")
    b = embed("квантовая связь и фотоны")
    assert np.allclose(a, b)
    assert pytest.approx(np.linalg.norm(a), rel=1e-5) == 1.0
    assert np.dot(a, embed("совсем другой текст про кофе")) < np.dot(a, b)


def test_pq_recall_and_size():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 256)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    pq = PQ(dim=256, m=16, k=16).fit(X)
    codes = pq.encode(X)
    assert codes.shape == (200, 16) and codes.dtype == np.uint8
    hits = 0
    for i in range(20):
        found, _ = pq.search(X[i], codes, topn=5)
        hits += i in found
    assert hits >= 18, f"recall@5 too low: {hits}/20"


def test_lm_learns_and_generates():
    lm = NGramLM(min_count=1).fit(["кофеин блокирует аденозиновые рецепторы в мозге"] * 3)
    assert lm.logprob("кофеин блокирует аденозиновые рецепторы") > lm.logprob("байкал замерзает зимой")
    assert "кофеин" in lm.generate("кофеин", 3, __import__("random").Random(1))


@pytest.fixture()
def agent(tmp_path):
    a = Agent(tmp_path / "kroha")
    for path in sorted(DATA.glob("*.txt")):
        a.learn_file(path)
    a.train()
    return a


def test_agent_answers_from_the_right_document(agent):
    cases = [
        ("какая максимальная глубина Байкала", "03_baikal.txt", "глубин"),
        ("сколько кофеина в чашке эспрессо", "04_coffee.txt", "кофеин"),
        ("как работает протокол BB84", "05_quantum.txt", "BB84"),
        ("сколько байт занимает индекс на миллион статей", "01_phone_ai.txt", "байт"),
    ]
    for question, source, keyword in cases:
        result = agent.ask(question)
        assert keyword.lower() in result["answer"].lower(), (question, result["answer"])
        assert any(source in s for s in result["sources"]), (question, result["sources"])


def test_memory_footprint_is_small(agent):
    stats = agent.stats()
    assert stats["bytes_per_doc_index"] == 16
    assert stats["index_bytes"] == stats["docs"] * 16
    assert stats["compression_vs_float32"] >= 64
    assert stats["total_kb"] < 100


def test_codes_only_mode_uses_sketch_offline(agent):
    agent.drop_payload()
    result = agent.ask("глубина Байкала", allow_network=False)
    assert result["answer"]
    assert result["docs"][0]["sketch"]


def test_incremental_learning_keeps_old_knowledge(agent):
    agent.learn("Марсоход Персеверанс собрал образцы породы в кратере Езеро.", source="mars.txt")
    agent.train()
    assert agent.ask("где Персеверанс собрал образцы")["answer"].lower().find("езеро") >= 0
    assert "Байкал" in agent.ask("что такое Байкал")["answer"] or agent.ask("глубина Байкала")["sources"]
