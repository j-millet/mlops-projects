import re
from pathlib import Path


def get_file_ignore_pattern(ignore_file_path: str | Path) -> re.Pattern:
    """
    Parse ignore patterns from an ignore file and return a compiled regex pattern.

    Args:
        ignore_file_path (str): The path to the ignore file.
    Returns:
        re.Pattern: A compiled regex pattern for the ignore patterns.
    """
    path = Path(ignore_file_path)
    if not path.is_file():
        return re.compile(r"^$")
    patterns = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            line_before_comment = line.split("#", 1)[0].strip()  # Remove comments
            if line_before_comment:
                patterns.append(line_before_comment)
    combined_pattern = "|".join(f"({pattern})" for pattern in patterns)
    return re.compile(combined_pattern)
