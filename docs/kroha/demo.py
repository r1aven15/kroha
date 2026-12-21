"""End-to-end demo on the bundled corpus: learn, train, ask, shrink."""

from __future__ import annotations

import random
from pathlib import Path

from .agent import Agent

QUESTIONS = [
    "какая максимальная глубина Байкала",
    "сколько кофеина в чашке эспрессо",
    "что такое продуктовое квантование",
    "как работает протокол BB84",
    "сколько памяти занимает индекс на миллион статей",
]


def _rule(title: str) -> None:
    print(f"\n{'─' * 72}\n{title}\n{'─' * 72}")


def run_demo(agent: Agent, urls: list[str] | None = None) -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    _rule("1. Учимся читать")
    for path in sorted(data_dir.glob("*.txt")):
        n = agent.learn_file(path)
        print(f"  {path.name:22} -> {n} фрагментов")
    for url in urls or []:
        n = agent.learn_url(url)
        print(f"  {url[:60]:22} -> {n} фрагментов")

    _rule("2. Тренировка на устройстве (кодовые книги + своя языковая модель)")
    stats = agent.train()
    print(f"  документов в памяти: {stats['docs']}")
    print(f"  индекс: {stats['index_bytes']} байт ({stats['bytes_per_doc_index']} байт/документ)")
    print(f"  тексты: {stats['payload_bytes']} байт, модели: {stats['model_bytes']}")
    print(f"  всего: {stats['total_kb']} КБ; float32-векторы стоили бы {stats['float32_baseline_kb']} КБ")
    print(f"  сжатие индекса: x{stats['compression_vs_float32']}")

    _rule("3. Спрашиваем")
    for question in QUESTIONS:
        result = agent.ask(question)
        print(f"\n  Вопрос: {question}")
        print(f"  Ответ:  {result['answer'][:300]}")
        print(f"  ({result['confidence']}, {result['latency_ms']} мс, {', '.join(result['sources'])[:70]})")

    _rule("4. Диалог и навыки: агент, а не поиск")
    for message in (
        "привет",
        "что ты умеешь",
        "сколько будет 17 процентов от 300",
        "запомни, что забрать посылку в 18:00",
        "что ты помнишь",
        "напомни через 0 секунд полить цветы",
        "привет",
        "когда я скажу устал, отвечай отдохни",
        "устал",
    ):
        result = agent.respond(message)
        print(f"\n  ты:    {message}")
        print(f"  кроха: {result['answer'][:260]}")
        print(f"         [{result['intent']} · {result['latency_ms']} мс · {' → '.join(result['trace'])}]")

    _rule("5. Агент делает: сайт по прочитанному материалу")
    for message in (
        "создай сайт для кофейни",
        "сделай кнопку красной",
        "добавь раздел Отзывы",
    ):
        result = agent.respond(message)
        print(f"\n  ты:    {message}")
        print(f"  кроха: {result['answer']}")
    slug = agent.current_project()
    if slug:
        page = agent.projects / slug / "index.html"
        print(f"  файл: {page} ({page.stat().st_size} байт)")
        print(f"  открыть в веб-чате: /site/{slug}/")

    _rule("6. Что реально лежит в памяти: коды и их расшифровка")
    code = agent.bank.codes[0]
    print(f"  код документа: {code.tobytes().hex()}")
    print(f"  как числа:     {code.tolist()[:16]}")
    print(f"  расшифровка:   {agent.sketch(code)[:200]}")

    _rule("7. Своя языковая модель (триграммы, обучена здесь же)")
    rng = random.Random(7)
    print(f"  продолжение фразы: {agent.lm.generate('квантование памяти', 12, rng)}")
    print(f"  размер модели: {(agent.home / 'lm.pkl').stat().st_size / 1024:.1f} КБ")

    _rule("8. Режим «только коды»: тексты удаляем, остаются 16 байт на документ")
    freed = agent.drop_payload()
    print(f"  освобождено: {freed} байт, на диске осталось {agent.stats()['total_kb']} КБ")
    result = agent.ask("какая максимальная глубина Байкала", allow_network=False)
    print(f"  офлайн-ответ из одних кодов: {result['answer'][:220]}")
    if urls:
        result = agent.ask("что такое Байкал", allow_network=True)
        print(f"  ответ с догрузкой из сети: {result['answer'][:220]}")
        print(f"  текст подтянут из интернета: {result['used_internet']}")
