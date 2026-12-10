"""Extend prepared flights with columns copied from the original CSVs."""

import argparse
import json
from pathlib import Path
import tempfile

import pandas as pd

from flight_delay.data.audit import PROJECT_ROOT, sha256
from flight_delay.data.prepare import write_json


def extract_raw_columns(data_dir, sources, target, chunksize, columns):
    target.mkdir()
    for source in sources:
        path = data_dir / source["file"]
        before = path.stat()
        rows = 0
        with pd.read_csv(
            path, usecols=columns, dtype=str,
            keep_default_na=False, na_filter=False, chunksize=chunksize,
        ) as chunks:
            for block, frame in enumerate(chunks):
                frame.to_parquet(target / f"{path.stem}-{block}.parquet", index=False)
                rows += len(frame)
        digest = sha256(path)
        after = path.stat()
        if (
            rows != source["rows"]
            or digest != source["sha256"]
            or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
        ):
            raise ValueError(f"{path} does not match the CSV used to build the base dataset")
        print(f"Extracted raw columns from {path.name}", flush=True)


def append_raw_columns(frame, extracted, chunksize, columns):
    # The base preparation encodes the CSV year and zero-based row position in row_id.
    row_id = frame["row_id"].astype("int64")
    year = row_id // 100_000_000
    position = row_id % 100_000_000
    blocks = []
    for (year_value, block), positions in position.groupby([year, position // chunksize]):
        raw = pd.read_parquet(extracted / f"flights_{year_value}-{block}.parquet")
        selected = raw.iloc[(positions % chunksize).to_numpy()].set_axis(positions.index)
        blocks.append(selected)
    if blocks:
        frame[columns] = pd.concat(blocks).reindex(index=frame.index, columns=columns)
    else:
        for column in columns:
            frame[column] = pd.Series(dtype=str)
    return frame


def prepare_extended_raw(source, output, data_dir, chunksize=100_000, *, feature_schema=None):
    if feature_schema is None:
        config = json.loads((PROJECT_ROOT / "configs/shortv2.json").read_text(encoding="utf-8"))
        feature_schema = config["feature_schema"]
    columns = [field["name"] for field in feature_schema]
    source, output, data_dir = (Path(path).resolve() for path in (source, output, data_dir))
    for dependency in (source, data_dir):
        if output == dependency or dependency in output.parents or output in dependency.parents:
            raise ValueError("The output must be separate from both input datasets")
    if output.exists():
        raise FileExistsError(output)

    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    monthly = sorted(source.glob("monthly/month=*/*.parquet"))
    legacy = sorted(
        path
        for folder in ("train", "validation", "test")
        for path in source.glob(f"{folder}/month=*/*.parquet")
    )
    if (monthly and legacy) or not (monthly or legacy):
        raise ValueError("Expected one prepared partition layout")
    paths = [*(monthly or legacy), source / "monthly_sample.parquet"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-extended-raw-", dir=output.parent) as tmp:
        extracted = Path(tmp) / "raw"
        stage = Path(tmp) / "dataset"
        extract_raw_columns(data_dir, manifest["sources"], extracted, chunksize, columns)
        for path in paths:
            frame = append_raw_columns(pd.read_parquet(path), extracted, chunksize, columns)
            destination = stage / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(destination, index=False)
        manifest["feature_schema"] = feature_schema
        manifest["base_manifest_sha256"] = sha256(manifest_path)
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    print(f"Prepared {len(paths)} extended Parquet files in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/processed_extended_raw"))
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    prepare_extended_raw(args.source, args.output, args.data_dir)


if __name__ == "__main__":
    main()
