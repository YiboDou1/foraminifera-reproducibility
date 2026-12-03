"""Reassemble a model from downloaded Release fragments and verify SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path


def combine(entry, parts, output):
    temporary = output.with_name(output.name + ".incomplete")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    full = hashlib.sha256()
    size = 0
    try:
        with temporary.open("xb") as model:
            for specification in entry["parts"]:
                name = specification["name"]
                if Path(name).name != name:
                    raise ValueError(f"Unexpected part filename: {name}")
                piece = (parts / name).read_bytes()
                if len(piece) != specification["bytes"] or hashlib.sha256(piece).hexdigest() != specification["sha256"]:
                    raise ValueError(f"Hash or size mismatch for {name}")
                model.write(piece)
                full.update(piece)
                size += len(piece)
        if size != entry["bytes"] or full.hexdigest() != entry["sha256"]:
            raise ValueError("Hash or size mismatch for the reassembled model")
        temporary.rename(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="checkpoint-parts.json from the Release")
    parser.add_argument("filename", help="The original .pt or adapter .zip filename")
    parser.add_argument("parts", type=Path, help="Directory containing the downloaded fragments")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    index = json.loads(args.manifest.read_text("utf-8"))
    entry = next((item for item in index["weights"] if item["file"] == args.filename), None)
    if entry is None:
        parser.error(f"No entry for {args.filename}")
    destination = args.output or Path(args.filename)
    combine(entry, args.parts, destination)
    print(f"Verified {destination} ({entry['sha256']})")
