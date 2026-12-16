"""CLI for input quality checks and paired survey attributes."""

import argparse
import json

from .data_audit.audit import audit_challenge3
from .data_ingest.manifest import challenge3_availability
from .settings import ApplicationSettings


def main() -> None:
    parser = argparse.ArgumentParser(description="Reservoir Time Machine actual-data utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "audit"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--root", default=None, help="Authorized dataset root (or RTM_CHALLENGE3_ROOT).")
        if command == "audit":
            sub.add_argument("--output", help="Optional local JSON output path; no sample values or coordinates included.")
    inspect = subparsers.add_parser("inspect-pair", help="Check headers and trace-key coverage without reading amplitudes.")
    inspect.add_argument("config", help="Path to a survey pair JSON configuration.")
    attributes = subparsers.add_parser("pair-attributes", help="Write chunked 3D change attributes.")
    attributes.add_argument("config", help="Path to a survey pair JSON configuration.")
    attributes.add_argument("--output", required=True, help="New or private directory for analysis outputs.")
    attributes.add_argument("--scratch-dir", help="Directory with room for both temporary float32 cubes.")
    attributes.add_argument("--window-samples", type=int, default=9, help="NRMS window in samples.")
    viewer = subparsers.add_parser("export-html", help="Export an offline HTML survey viewer.")
    viewer.add_argument("config", help="Path to the survey pair JSON configuration.")
    viewer.add_argument("--output", required=True, help="New HTML file containing the selected pair.")
    viewer.add_argument("--screen-sample", type=int, help="Optional crop-relative sample for classical ML screening.")
    args = parser.parse_args()
    if args.command in ("inspect-pair", "pair-attributes", "export-html"):
        from .data_ingest.survey_pair import PairConfig, open_survey_pair

        try:
            config = PairConfig.read(args.config)
            if args.command == "inspect-pair":
                with open_survey_pair(config) as pair:
                    report = pair.report
            elif args.command == "export-html":
                from .web.export import export_html

                report = export_html(config, args.output, screen_sample=args.screen_sample)
            else:
                from .processing.survey_pair import run_survey_pair_attributes

                report = run_survey_pair_attributes(config, args.output, scratch_dir=args.scratch_dir,
                                                    window_samples=args.window_samples)
        except (OSError, ValueError, RuntimeError, MemoryError, OverflowError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    root = args.root or str(ApplicationSettings.from_environment().challenge3_root)
    report = challenge3_availability(root) if args.command == "status" else audit_challenge3(root)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if getattr(args, "output", None):
        from pathlib import Path
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
