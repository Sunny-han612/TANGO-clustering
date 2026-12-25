"""Fetch and verify the eight upstream inputs without overwriting local edits."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/SWJTU-ML/TANGO_code/8ce4d380293b29853f4e4cbb13679e8e1f6722aa/Datasets"
EXPECTED = {
    "DS1.txt": "23b91d5386f6e3ce932b969cee725a1872ce4774b0687493b6944d987ba31dfb",
    "DS2.txt": "177181ccdc3d67d9bb4ce91a043461c56249aaa7b74f4f3d7f7d7a5728c28e5a",
    "DS3.txt": "7ac9c18120b83d065997b5fc6a8a5431d60c57e6586c57eb3fd821b1b37d39d3",
    "DS4.txt": "81693d3156311a2cd63fe126b527c0c82235a1dab7b1dff2979aea1ad0a929d3",
    "banknote.txt": "33a88605beae562411d2601e0504af2f3bbeb8a376d8293be2199a3a57ef1c92",
    "heartEW.txt": "1c1afa8ad33db6ede15eeb2354b8ea10d950ac1fe5e9810a598c078cab52cebb",
    "synthetic-control.txt": "3d2071de441b416c9f58636cdcafa2589098e7d34867ec401a2775f73efa0ebf",
    "wdbc.txt": "e96937ae14ca5fcab145cefa2bec99969e313ae1235a7780502972618089331a"
}


def main():
    root = Path(__file__).resolve().parent / "data"
    root.mkdir(exist_ok=True)
    for name, expected in EXPECTED.items():
        path = root / name
        if path.exists():
            content = path.read_bytes()
        else:
            folder = "Synthetic" if name.startswith("DS") else "Real-world"
            with urlopen(f"{BASE}/{folder}/{name}", timeout=60) as response:
                content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected contents of {name}. Verify the source and line endings.")
        if not path.exists():
            with path.open("xb") as output:
                output.write(content)
        print("Verified", name)


if __name__ == "__main__":
    main()
