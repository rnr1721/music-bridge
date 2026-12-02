"""Allow `python -m music_bridge ...`."""
import sys

from .cli import main

sys.exit(main())
