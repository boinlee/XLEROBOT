"""Install only the scene inputs from the verified December 20 distribution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DIGEST = "a2db5e975c5a7332740131020844f4030c9b62f69c2421114b66b972b5aa20b8"


def prepare(archive):
    assets = json.loads((ROOT / "assets.json").read_text(encoding="utf-8"))
    with archive.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != DIGEST:
            raise SystemExit("Expected the original 04 Isaac Sim v4 ZIP (2026-12-20).")
        stream.seek(0)
        with ZipFile(stream) as package:
            for path, expected in assets.items():
                dest = (ROOT / path).resolve()
                if not dest.is_relative_to(ROOT):
                    raise SystemExit(f"Invalid asset path: {path}")
                if dest.exists():
                    if sha256(dest.read_bytes()).hexdigest() != expected:
                        raise SystemExit(f"Existing file differs, preserved: {path}")
                    continue
                data = package.read("IsaacSim_Ready_20261220/" + path)
                if sha256(data).hexdigest() != expected:
                    raise SystemExit(f"Asset mismatch: {path}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as output:
                    output.write(data)
    print(f"Verified {len(assets)} assets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    prepare(parser.parse_args().archive)
