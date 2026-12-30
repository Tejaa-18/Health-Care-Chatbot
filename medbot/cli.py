"""Chat in the terminal: ``python -m medbot.cli``."""

from medbot.engine import ChatEngine


def main() -> None:
    print("Loading MedBot...")
    engine = ChatEngine.load()
    print("MedBot gives general health information, not medical advice. In an emergency, call 112.")
    print('Type a question, or "quit" to leave.\n')
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message.lower() in {"quit", "exit"}:
            return
        if not message:
            continue
        reply = engine.respond(message)
        print(f"\nMedBot: {reply.text}")
        for title, url in reply.sources:
            print(f"  Source: {title} ({url})")
        print()


if __name__ == "__main__":
    main()
