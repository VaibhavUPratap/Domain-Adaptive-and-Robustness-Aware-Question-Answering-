"""Package the approved Member 2 inputs and completed QA runs for a private notebook."""

import argparse
import tarfile
from pathlib import Path

from src.utils.experiment_io import file_hash, read_json


QA_PROTOCOL = Path("configs/techqa_member2_qa_protocol.json")
SOURCE_PROTOCOL = Path("configs/techqa_member2_source_qa_protocol.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    qa, source = read_json(QA_PROTOCOL), read_json(SOURCE_PROTOCOL)
    if (qa.get("team_approved") is not True or source.get("team_approved") is not True
            or source["qa_protocol_sha256"] != file_hash(QA_PROTOCOL)):
        parser.error("Matching approved TechQA and source QA protocols are required.")

    verified = {qa["splits_manifest"]: qa["splits_sha256"]}
    verified.update({qa["qa"][name]: digest for name, digest in qa["qa_input_sha256"].items()})
    verified.update({qa["robustness"][name]: digest for name, digest in qa["robustness"]["sha256"].items()})
    verified.update({source[name]: source[f"{name}_sha256"] for name in ("source_train", "source_tuning", "trainer")})
    for path, digest in verified.items():
        if file_hash(path) != digest:
            parser.error(f"Approved input has changed: {path}")

    files = {QA_PROTOCOL, SOURCE_PROTOCOL, *map(Path, verified), Path("LICENSE")}
    for folder in ("src", "experiments/data_scarcity", "experiments/adversarial"):
        files.update(Path(folder).rglob("*.py"))
    release = Path("data/raw/TechQA")
    files.update(release / name for name in ("README.txt", "CDLA-Permissive-v1.0.pdf", "evaluation.py"))
    for checkpoint in qa["dapt_checkpoint"].values():
        directory = Path(checkpoint)
        files.update(directory / name for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"))
    runs = Path("results/metrics/techqa/qa")
    for run in sorted(runs.glob("official-*")):
        if (run / "robustness/paired_scores.jsonl").is_file():
            files.update(path for path in run.rglob("*") if path.is_file() and not path.name.startswith("."))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".partial")
    if args.output.exists() or temp.exists():
        parser.error("Choose a new archive path.")
    with tarfile.open(temp, "x:gz", compresslevel=1) as archive:
        for path in sorted(files):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected a regular input file: {path}")
            archive.add(path, arcname=path.as_posix(), recursive=False)
    temp.rename(args.output)
    print(f"Packaged {len(files)} files in {args.output} ({args.output.stat().st_size / 2**30:.2f} GiB).")


if __name__ == "__main__":
    main()
