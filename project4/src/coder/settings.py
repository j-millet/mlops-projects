import os
from pathlib import Path

from coder.helpers import get_file_ignore_pattern

FILE_IGNORE_PATTERN = get_file_ignore_pattern(Path(os.getcwd()) / ".coderignore")
