"""Command line: python -m kroha.cli learn data/*.txt && python -m kroha.cli ask "..."."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import Agent


def _open(args) -> Agent:
    return Agent(args.home, m=args.m, k=args.k, keep_payload=not args.codes_only)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kroha", description="Крошечный ИИ-агент с памятью 16 байт на документ")
    parser.add_argument("--home", default=".kroha", help="каталог памяти агента")
    parser.add_argument("--m", type=int, default=16, help="байт на документ (16 подпространств)")
    parser.add_argument("--k", type=int, default=256, help="центроидов на подпространство")
    parser.add_argument("--codes-only", action="store_true", help="не хранить тексты, брать их из сети")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_learn = sub.add_parser("learn", help="прочитать файлы или URL")
    p_learn.add_argument("targets", nargs="+")

    sub.add_parser("train", help="обучить кодовые книги и языковую модель")

    p_ask = sub.add_parser("ask", help="задать вопрос")
    p_ask.add_argument("question")
    p_ask.add_argument("--offline", action="store_true", help="не обращаться в сеть")

    sub.add_parser("stats", help="сколько памяти занято")

    p_drop = sub.add_parser("drop-payload", help="удалить тексты, оставить только коды")
    p_drop.add_argument("--yes", action="store_true")

    p_demo = sub.add_parser("demo", help="полный сценарий на встроенном корпусе")
    p_demo.add_argument("--url", action="append", default=[], help="дополнительно прочитать страницу")

    args = parser.parse_args(argv)
    agent = _open(args)

    if args.cmd == "learn":
        for target in args.targets:
            if target.startswith("http"):
                n = agent.learn_url(target)
            else:
                n = agent.learn_file(target)
            print(f"прочитано {n} фрагментов: {target}")
        print(json.dumps(agent.train(), ensure_ascii=False, indent=2))

    elif args.cmd == "train":
        print(json.dumps(agent.train(), ensure_ascii=False, indent=2))

    elif args.cmd == "ask":
        result = agent.ask(args.question, allow_network=not args.offline)
        print(result["answer"])
        print()
        print(f"уверенность: {result['confidence']}  задержка: {result['latency_ms']} мс")
        for src in result["sources"]:
            print(f"источник: {src}")

    elif args.cmd == "stats":
        print(json.dumps(agent.stats(), ensure_ascii=False, indent=2))

    elif args.cmd == "drop-payload":
        freed = agent.drop_payload()
        print(f"освобождено {freed} байт; тексты теперь берутся из сети")

    elif args.cmd == "demo":
        from .demo import run_demo

        run_demo(agent, urls=args.url)

    return 0


if __name__ == "__main__":
    sys.exit(main())
