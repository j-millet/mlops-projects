import os
import re

from coder.tool.file import FSTool
from coder.tool.helpers import get_file_info


class RegexSearch(FSTool):
    def _execute(self, pattern: str):
        """
        Search for a regex pattern in document files.
        Search is case-insensitive and multiline.

        Args:
            pattern (str): The regex pattern to search for in the file contents.

        Returns:
            str: A message with the search results.
        """

        abs_path = self.resolve_path(None)
        if not os.path.exists(abs_path):
            return f"Path '{abs_path}' does not exist."

        if not abs_path.startswith(self.current_wd) and not self.get_confirmation(
            f"Are you sure you want to search for a pattern outside the current working directory ({self.current_wd})?"
        ):
            return "Operation cancelled. The user did not confirm the action."

        matches = []
        for root, _, files in os.walk(abs_path):
            for file in files:
                file_path = os.path.join(root, file)

                if self.file_ignored(file_path):
                    continue

                try:
                    with open(file_path, "r") as f:
                        content = f.read()
                        if re.search(pattern, content, re.IGNORECASE + re.MULTILINE):
                            matches.append(file_path)
                except Exception:
                    continue

        def format_match(match_path: str) -> str:
            # get file path relevant to path
            # e.g for path = ~/ and match_path = /home/user/subfolder/file.txt, return subfolder/file.txt
            rel_path = os.path.relpath(match_path, abs_path)
            return get_file_info(abs_path, rel_path)

        if matches:
            return f"Pattern '{pattern}' found in:\n" + "\n".join(
                [f"- {format_match(match)}" for match in matches]
            ), f"Found {len(matches)} matches for '{pattern}."
        else:
            return f"No matches found for pattern '{pattern}'."
