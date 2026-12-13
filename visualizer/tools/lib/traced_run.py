"""Run a Python tool of the viewer's as `python3 -I TOOL ARGS...` runs it, and say which files it read.

    python3 -I tools/lib/traced_run.py RECORD TOOL [ARGS...]

The tool runs in this process, as its own `__main__` (runpy), with `sys.argv` as it would have it, and exits as it
exits. Into RECORD (JSON) goes every file it opened for reading or imported, as absolute paths, whatever becomes of the
run: each file Python's audit hook saw opened without writing (an import's source too, which Python opens through
io.open_code), and the source of every module that stands in `sys.modules` at the end (a module whose compiled copy was
read in place of its source is named by its source). Compiled copies (`__pycache__`) are left out: their sources stand
in their place. The site's packages are kept by what their makers and the packager read (tools/lib/site_packages.mjs,
the cache of made packages), so that a change to any file a package was made from misses the cache. Standard library
only.
"""

import json
import os
import runpy
import sys

READ_ONLY = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def main():
    record, tool, *args = sys.argv[1:]
    seen = set()

    def hook(event, details):
        if event != "open" or not details:
            return
        name, mode = details[0], details[1] if len(details) > 1 else None
        flags = details[2] if len(details) > 2 else 0
        if not isinstance(name, (str, bytes, os.PathLike)) or isinstance(name, int):
            return
        if isinstance(mode, str):
            if any(letter in mode for letter in "wax+"):
                return
        elif isinstance(flags, int) and flags & READ_ONLY:
            return
        seen.add(os.path.abspath(os.fsdecode(name)))

    sys.addaudithook(hook)
    sys.argv = [tool, *args]
    code = 0
    try:
        runpy.run_path(tool, run_name="__main__")
    except SystemExit as stop:
        code = stop.code
    finally:
        for module in list(sys.modules.values()):
            source = getattr(module, "__file__", None)
            if isinstance(source, str) and source.endswith(".py"):
                seen.add(os.path.abspath(source))
        files = sorted(name for name in seen if "__pycache__" not in name.split(os.sep) and os.path.isfile(name))
        with open(record, "w", encoding="utf-8") as out:
            json.dump({"tool": os.path.abspath(tool), "read": files}, out)
    sys.exit(code)


if __name__ == "__main__":
    main()
