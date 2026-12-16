import argparse
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path

from experiment_runtime import open_experiment_runtime


def _read_prompt(filename: str) -> str:
    try:
        prompt = Path(filename).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise argparse.ArgumentTypeError(f"Cannot read {filename}: {error}") from error
    if not prompt.strip():
        raise argparse.ArgumentTypeError(f"Empty system prompt in {filename}")
    return prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Signal experiment with inclusive YYYY-MM-DD periods.")
    parser.add_argument("--prices", type=Path, required=True, help="Intraday VWAP workbook")
    parser.add_argument("--news", type=Path, required=True, help="News ZIP or directory")
    parser.add_argument(
        "--output-root", type=Path, default=Path("runs"), help="Sample and transcript directory (default: runs)",
    )
    parser.add_argument("--training-period", nargs=2, type=date.fromisoformat, required=True, metavar=("START", "END"))
    parser.add_argument("--validation-period", nargs=2, type=date.fromisoformat, required=True, metavar=("START", "END"))
    parser.add_argument("--prompt-a", type=_read_prompt, required=True, metavar="FILE", help="A's system prompt")
    parser.add_argument("--prompt-b", type=_read_prompt, required=True, metavar="FILE", help="B's system prompt")
    parser.add_argument("-k", "--k", type=int, required=True, help="Candidates per round")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k must be at least 1")

    with open_experiment_runtime(
        price_path=args.prices,
        news_path=args.news,
        output_root=args.output_root,
        training_period=tuple(args.training_period),
        validation_period=tuple(args.validation_period),
        system_prompt_a=args.prompt_a,
        system_prompt_b=args.prompt_b,
    ) as runtime:
        result = runtime.run(k=args.k)
        report = {
            "workspace_volume": runtime.sandbox.workspace_volume,
            "transcript_dir": runtime.transcript_dir,
            **asdict(result),
        }

    print(json.dumps(report, ensure_ascii=False, default=str, indent=2))


if __name__ == "__main__":
    main()
