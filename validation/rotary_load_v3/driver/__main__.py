"""CLI entrypoint for `python -B -m validation.rotary_load_v3.driver`."""

import sys

from validation.rotary_load_v3.driver.runner import main

if __name__ == "__main__":
    sys.exit(main())
