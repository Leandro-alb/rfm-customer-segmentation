from __future__ import annotations

from pathlib import Path

from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    dataset = fetch_ucirepo(id=352)
    df = dataset.data.original.copy()
    output_path = DATA_DIR / "online_retail.parquet"
    df.to_parquet(output_path, index=False)
    print(f"Datensatz gespeichert unter {output_path}")


if __name__ == "__main__":
    main()
