from __future__ import annotations

import argparse

from jepa_etc.runners.evaluate import run_evaluate
from jepa_etc.runners.export_upstream import run_export_upstream
from jepa_etc.runners.prepare_splits import run_prepare_splits
from jepa_etc.runners.pretrain import run_pretrain
from jepa_etc.runners.run_all import run_all_experiments


def _normalize_feather_arg(feather_args: list[str] | None) -> str | list[str] | None:
    if not feather_args:
        return None
    return feather_args[0] if len(feather_args) == 1 else feather_args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jepa-etc",
        description="JEPA Encrypted Traffic Classification experiment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_splits = sub.add_parser("prepare-splits", help="Deduplicate .feather and freeze fold splits")
    p_splits.add_argument("--config", default="configs/data.yaml")
    p_splits.add_argument(
        "--feather",
        action="extend",
        nargs="+",
        default=None,
        help="Override .feather file(s) or directory path",
    )
    p_splits.add_argument("--manifest", default=None, help="Override output manifest JSON path")

    p_pre = sub.add_parser("pretrain", help="Pre-train an SSL model strictly on D_unlabel")
    p_pre.add_argument("--method", required=True, choices=["jepa", "yatc", "et_bert"])
    p_pre.add_argument("--config", required=True)
    p_pre.add_argument("--fold", default="all", help="Fold index, comma-list, or 'all'")
    p_pre.add_argument("--device", default="auto", help="'auto', 'cpu', or 'cuda'")
    p_pre.add_argument("--feather", action="extend", nargs="+", default=None)
    p_pre.add_argument("--manifest", default=None)
    p_pre.add_argument("--epochs", type=int, default=None)
    p_pre.add_argument("--output-dir", default=None, help="Override output directory")

    p_eval = sub.add_parser("evaluate", help="Evaluate frozen probes or classical baselines")
    p_eval.add_argument(
        "--method",
        required=True,
        choices=["classical", "jepa", "vit_randinit", "yatc", "et_bert"],
    )
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--fold", default="all")
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--feather", action="extend", nargs="+", default=None)
    p_eval.add_argument("--manifest", default=None)
    p_eval.add_argument("--output-dir", default=None, help="Override output directory")

    p_exp = sub.add_parser(
        "export-upstream",
        help="Export frozen fold splits for upstream ET-BERT/YaTC parity checks",
    )
    p_exp.add_argument("--config", default="configs/data.yaml")
    p_exp.add_argument("--fold", type=int, default=0)
    p_exp.add_argument("--format", required=True, choices=["et_bert_tsv", "yatc_mfr"])
    p_exp.add_argument("--out-dir", default="outputs/upstream_export")
    p_exp.add_argument("--feather", action="extend", nargs="+", default=None)
    p_exp.add_argument("--manifest", default=None)

    p_all = sub.add_parser(
        "run-all",
        help="Run enabled algorithms from an experiment YAML with resume and combined summaries",
    )
    p_all.add_argument("--config", default="configs/experiment.yaml")
    p_all.add_argument("--feather", action="extend", nargs="+", default=None)
    p_all.add_argument("--manifest", default=None)
    p_all.add_argument("--fold", default=None)
    p_all.add_argument("--device", default=None)
    p_all.add_argument("--epochs", type=int, default=None)
    p_all.add_argument("--output-dir", default=None)
    p_all.add_argument("--no-resume", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    feather_override = _normalize_feather_arg(args.feather)

    if args.command == "prepare-splits":
        run_prepare_splits(
            data_config_path=args.config,
            feather_override=feather_override,
            manifest_override=args.manifest,
        )
    elif args.command == "pretrain":
        run_pretrain(
            method=args.method,
            config_path=args.config,
            fold_arg=args.fold,
            device_arg=args.device,
            feather_override=feather_override,
            manifest_override=args.manifest,
            epochs_override=args.epochs,
            output_dir_override=args.output_dir,
        )
    elif args.command == "evaluate":
        run_evaluate(
            method=args.method,
            config_path=args.config,
            fold_arg=args.fold,
            device_arg=args.device,
            feather_override=feather_override,
            manifest_override=args.manifest,
            output_dir_override=args.output_dir,
        )
    elif args.command == "export-upstream":
        run_export_upstream(
            data_config_path=args.config,
            fold_id=args.fold,
            export_format=args.format,
            out_dir=args.out_dir,
            feather_override=feather_override,
            manifest_override=args.manifest,
        )
    elif args.command == "run-all":
        run_all_experiments(
            experiment_config_path=args.config,
            fold_arg=args.fold,
            device_arg=args.device,
            feather_override=feather_override,
            manifest_override=args.manifest,
            epochs_override=args.epochs,
            output_dir_override=args.output_dir,
            resume_override=False if args.no_resume else None,
        )


if __name__ == "__main__":
    main()
