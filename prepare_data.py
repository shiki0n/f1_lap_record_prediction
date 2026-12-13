import argparse
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd


PARQUET_NAME = "f1_research_dataset_with_risk_safetycar.parquet"
CSV_PATH = Path(__file__).resolve().with_name("f1_research_dataset.csv")
EXPECTED_SHAPE = (89_980, 35)


def read_dataset(source: Path) -> pd.DataFrame:
    if source.suffix.lower() == ".parquet":
        return pd.read_parquet(source)

    with ZipFile(source) as archive:
        members = [
            member
            for member in archive.infolist()
            if PurePosixPath(member.filename).name == PARQUET_NAME
        ]
        if len(members) != 1:
            raise ValueError(f"В ZIP ожидается один файл с именем {PARQUET_NAME}.")
        return pd.read_parquet(BytesIO(archive.read(members[0])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Скачанный ZIP или сводный Parquet")
    args = parser.parse_args()
    if args.source.suffix.lower() not in {".zip", ".parquet"}:
        parser.error("Укажите файл ZIP или Parquet.")
    if CSV_PATH.exists():
        parser.exit(message=f"CSV уже существует: {CSV_PATH}\n")

    laps = read_dataset(args.source)
    if laps.shape != EXPECTED_SHAPE:
        parser.error(f"Ожидался файл версии 1 размером {EXPECTED_SHAPE}, получено {laps.shape}.")
    laps.to_csv(CSV_PATH, index=False, mode="x")
    print(f"CSV создан: {CSV_PATH} ({len(laps):,} строк)")


if __name__ == "__main__":
    main()
