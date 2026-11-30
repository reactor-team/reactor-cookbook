"""Prepare the public OpenPI Pi0.5 LIBERO checkpoint and tokenizer for Reactor."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

WEIGHT_SET = Path(__file__).with_name("weight_set.json")


def prepare(output: Path) -> None:
    for relative_path, item in json.loads(WEIGHT_SET.read_text()).items():
        path = output / relative_path
        if path.is_file() and path.stat().st_size == item["size"]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        object_name = quote(item["object"], safe="")
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{item['bucket']}/o/{object_name}"
            f"?alt=media&generation={item['generation']}"
        )
        print(f"Downloading {relative_path}", flush=True)
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=path.parent, prefix=f".{path.name}.", delete=False
            ) as file:
                temporary = Path(file.name)
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, file, length=1024 * 1024)
            if temporary.stat().st_size != item["size"]:
                raise ValueError(f"Incorrect download size for {relative_path}.")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    prepare(parser.parse_args().output)
