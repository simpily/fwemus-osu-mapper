"""v1 (rule-based) generator: the same as scripts/generate.py --rhythm rules.

    python scripts/generate_v1.py song.mp3 --artist "Artist" --title "Title"
"""

import sys

from generate import main

if __name__ == "__main__":
    sys.argv.insert(1, "--rhythm=rules")
    sys.exit(main())
