"""Generate, train, evaluate, or serve the synthetic inspection demo."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--data", type=Path, default=Path("data/smoke"))
    generate.add_argument("--profile", choices=("smoke", "study"), default="smoke")
    generate.add_argument("--seed", type=int, default=43117)
    train = commands.add_parser("train")
    evaluate = commands.add_parser("evaluate")
    for command in (train, evaluate):
        command.add_argument("--data", type=Path, default=Path("data/smoke"))
        command.add_argument("--run", type=Path, default=Path("runs/smoke"))
        command.add_argument("--threads", type=int, default=2)
    train.add_argument("--seed", type=int, default=81343)
    train.add_argument("--epochs", type=int, default=4)
    serve = commands.add_parser("serve")
    serve.add_argument("--run", type=Path, default=Path("evidence/study"))
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--threads", type=int, default=2)
    acquire = commands.add_parser("projection-development")
    acquire.add_argument("--data", type=Path, default=Path("data/projection-development"))
    lock = commands.add_parser("projection-freeze")
    lock.add_argument("--development", type=Path, default=Path("data/projection-development"))
    test = commands.add_parser("projection-evaluate")
    test.add_argument("--test", type=Path, default=Path("data/projection-test"))
    for stage in (lock, test):
        stage.add_argument("--run", type=Path, default=Path("runs/projection"))
        stage.add_argument("--legacy", type=Path, default=Path("evidence/study"))
        stage.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "generate":
        from .phantoms import save_dataset

        manifest = save_dataset(args.data, args.profile, args.seed)
        print(f"Wrote {len(manifest['cases'])} cases to {args.data}")
    elif args.command == "train":
        from .learning import train

        train(args.data, args.run, args.seed, args.epochs, args.threads)
    elif args.command == "evaluate":
        from .benchmark import evaluate

        evaluate(args.data, args.run, args.threads)
    elif args.command == "serve":
        import uvicorn

        from .server import create_app

        uvicorn.run(create_app(args.run, args.threads), host=args.host, port=args.port)
    elif args.command == "projection-development":
        from .projection_protocol import save_projection_data

        manifest = save_projection_data(args.data, "development")
        print(f"Wrote {len(manifest['cases'])} development cases to {args.data}")
    elif args.command == "projection-freeze":
        from .qualification import freeze

        freeze(args.development, args.run, args.legacy, args.threads)
    elif args.command == "projection-evaluate":
        from .qualification import evaluate

        evaluate(args.test, args.run, args.legacy, args.threads)


if __name__ == "__main__":
    main()
