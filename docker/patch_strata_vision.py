
#!/usr/bin/env python3

from pathlib import Path
import sys

SERVER = Path("/opt/strata/terminal/serve/server.py")

OLD = (
    '        if cfg.get("gpu"):\n'
    '            args.append("--gpu")\n'
)

NEW = (
    '        # Docker patch: force CPU Vision reader.\n'
    '        # Ignore cfg["gpu"] and never pass --gpu.\n'
)

def main():
    if not SERVER.is_file():
        sys.exit(f"ERROR: Strata server not found: {SERVER}")

    source = SERVER.read_text(encoding="utf-8")

    if OLD in source:
        source = source.replace(OLD, NEW, 1)
        SERVER.write_text(source, encoding="utf-8")
        print(f"PATCHED: {SERVER}")
    elif NEW in source:
        print(f"ALREADY PATCHED: {SERVER}")
    else:
        sys.exit(
            "ERROR: Expected Vision GPU block not found. "
            "Strata source may have changed."
        )

    verify = SERVER.read_text(encoding="utf-8")

    start = verify.find("    def reader_args(cfg: dict) -> list:")
    end = verify.find("    def _ensure_dir(", start)

    if start < 0 or end < 0:
        sys.exit("ERROR: Could not verify Vision.reader_args()")

    reader = verify[start:end]

    if 'args.append("--gpu")' in reader:
        sys.exit("ERROR: GPU argument is still present!")

    print("VERIFIED: Vision reader will not receive --gpu")


if __name__ == "__main__":
    main()
