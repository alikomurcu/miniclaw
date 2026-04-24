"""Entrypoint: python main.py"""

from miniclaw.engine import Engine


def main() -> None:
    engine = Engine()
    result = engine.run("Read notes.txt and summarize it.")
    print("\n=== RESULT ===")
    print(result.final_answer)
    print(f"({len(result.trace)} steps)")


if __name__ == "__main__":
    main()
