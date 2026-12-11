"""Main entry point to sacroml."""

from __future__ import annotations

import argparse
import json
import os
import sys

from sacroml.attacks.factory import run_attacks
from sacroml.config.attack import prompt_for_attack
from sacroml.config.target import prompt_for_target
from sacroml.reporting import convert_report_file
from sacroml.reporting.report import create_report


def _run_convert_report(args: argparse.Namespace) -> int:
    """Convert a legacy report.json into the new report format.

    Returns
    -------
    int
        Process exit code (0 on success, 1 if the output is schema-invalid).
    """
    if not os.path.isfile(args.input):
        print(f"Input report not found: {args.input}")
        return 1

    try:
        result = convert_report_file(
            args.input, args.output, validate=not args.no_validate
        )
    except json.JSONDecodeError as exc:
        print(f"Could not parse '{args.input}' as JSON: {exc}")
        return 1
    except OSError as exc:
        print(f"Could not read or write report: {exc}")
        return 1

    print(f"Converted '{args.input}' -> '{args.output}'")
    for dim, missing in result.coverage.items():
        if missing:
            print(f"  {len(missing)} uncatalogued {dim.replace('_', ' ')}: {missing}")
    if result.curve_warnings:
        print(
            f"  {len(result.curve_warnings)} curve-array notice(s); "
            "fpr/tpr/roc_thresh passed through unchanged."
        )
    if args.no_validate:
        return 0
    if result.is_valid:
        print("Converted report is schema-valid.")
        return 0
    n_errors = len(result.schema_errors)
    print(f"Converted report is NOT schema-valid ({n_errors} error(s)):")
    for err in result.schema_errors:
        print(f"  - {err}")
    return 1


def main() -> None:
    """Load target and attack configurations and run attacks."""
    parser = argparse.ArgumentParser(
        description="CLI for running attacks and generating config files"
    )

    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Run attacks
    run = subparsers.add_parser("run", help="Run attacks from YAML config files")
    run.add_argument("target_dir", type=str, help="Directory containing target.yaml")
    run.add_argument("attack_yaml", type=str, help="Attack YAML config")

    # Create target directory interactively
    subparsers.add_parser("gen-target", help="Generate Target YAML config")
    # Create attack configuration interactively
    subparsers.add_parser("gen-attack", help="Generate Attack YAML config")

    # Convert JSON to new format for report formatting
    convert = subparsers.add_parser(
        "convert-report",
        help="Convert a legacy report.json into the new report format",
    )
    convert.add_argument("input", type=str, help="Path to the legacy report.json")
    convert.add_argument("output", type=str, help="Path to write the new report")
    convert.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip JSON schema validation of the converted report",
    )

    # Create a formatted report using the new JSON
    report = subparsers.add_parser("gen-report", help="Generate a formatted report")
    report.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default="outputs",
        help="Attack output directory",
    )
    report.add_argument(
        "-c", "--config", type=str, default=None, help="Report YAML config"
    )
    report.add_argument(
        "-r",
        "--report-dir",
        type=str,
        default="report",
        help="Directory to save report",
    )

    # Execute
    args = parser.parse_args()

    if args.cmd == "run":
        if os.path.isdir(args.target_dir) and os.path.isfile(args.attack_yaml):
            run_attacks(args.target_dir, args.attack_yaml)
        else:
            print("Both files must exist to run attacks.")
    elif args.cmd == "gen-target":
        prompt_for_target()
    elif args.cmd == "gen-attack":
        prompt_for_attack()
    elif args.cmd == "convert-report":
        sys.exit(_run_convert_report(args))
    elif args.cmd == "gen-report":
        # automatically convert the old report
        report_json = os.path.join(args.output_dir, "report.json")
        convert_args = argparse.Namespace(
            input=report_json, output=report_json, no_validate=False
        )
        rc = _run_convert_report(convert_args)
        if rc != 0:
            sys.exit(rc)
        create_report(
            output_dir=args.output_dir, config=args.config, report_dir=args.report_dir
        )


if __name__ == "__main__":  # pragma:no cover
    main()
