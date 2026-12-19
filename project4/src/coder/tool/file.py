import os
import re
from pathlib import Path

from coder.tool.base import FSTool
from coder.tool.helpers import get_file_info


class DirectoryTree(FSTool):
    MAX_DEPTH = 5

    def _list_directory(
        self,
        path: Path,
        current_depth: int,
        max_depth: int,
        show_directory_only: bool,
        exclude_directories_pattern: str | None,
        spacer: str = "",
    ) -> str:
        files = os.listdir(path)
        if exclude_directories_pattern:
            files = [f for f in files if not re.search(exclude_directories_pattern, os.path.join(path, f))]

        results = []
        for i, file in enumerate(files):
            is_last = i == len(files) - 1
            file_path = os.path.join(path, file)

            if self.file_ignored(file_path):
                continue

            attacher = f"{'└' if is_last else '├'}── "
            if os.path.isdir(file_path):
                if current_depth < max_depth:
                    s = f"{spacer}{attacher}{file}/\n"
                    s += self._list_directory(
                        Path(file_path),
                        current_depth + 1,
                        max_depth,
                        show_directory_only,
                        exclude_directories_pattern,
                        spacer=spacer + "    " if is_last else spacer + "│   ",
                    )
                    results.append(s)
                else:
                    results.append(f"{spacer}{attacher}{get_file_info(path, file)}")
            elif not show_directory_only:
                results.append(f"{spacer}{attacher}{get_file_info(path, file)}")

        return "\n".join(results)

    def _execute(
        self,
    ):
        """
        List available document files.

        Returns:
            str: A tree representation of the files in the directory.
        """
        path = self.current_wd
        abs_path = self.resolve_path(path)

        if not os.path.exists(abs_path):
            return f"Path '{abs_path}' does not exist."
        # if path is outside cwd, ask for confirmation
        if not abs_path.startswith(self.current_wd) and not self.get_confirmation(
            f"Are you sure you want to list files outside the current working directory ({self.current_wd})?"
        ):
            return "Operation cancelled. The user did not confirm the action."

        return f"{path}/\n" + self._list_directory(
            Path(abs_path),
            current_depth=0,
            max_depth=1,
            show_directory_only=False,
            exclude_directories_pattern=None,
        ), f"Listed {path}"


class ReadFile(FSTool):
    def _execute(self, file_path: str, start_line: int = 0, end_line: int = -1):
        """
        Read the content of a file at file_path.
        Line numbers are included in the output for better readability.

        Args:
            file_path (str): The path to the file to read.
            start_line (int): The line to start reading from. If 0, reads from the beginning.
            end_line (int): The line to stop reading at. If -1, reads to the end.
        Returns:
            str: The content of the file.
        """
        path = self.resolve_path(file_path)
        if self.file_ignored(path):
            return (
                f"Access to '{file_path}' is denied due to ignore patterns.",
                f"Model tried to read '{file_path}', but it is ignored by the ignore patterns.",
            )

        if not path.startswith(self.current_wd) and not self.get_confirmation(
            f"Are you sure you want to read the file '{file_path}' outside the current working directory ({self.current_wd})?"
        ):
            return "Operation cancelled. The user did not confirm the action."

        try:
            total_lines = sum(1 for _ in open(path))
            max_digits = len(str(total_lines))
            with open(path, "r") as f:
                return "".join(
                    f"{i:0{max_digits}d}| {line}"
                    for i, line in enumerate(f.readlines(), start=0)
                    if (start_line <= i <= end_line or end_line == -1)
                ), f"Read lines {start_line} to {end_line if end_line != -1 else total_lines} from '{file_path}'."
        except FileNotFoundError:
            return f"File '{file_path}' not found."
