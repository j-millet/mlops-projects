import os
from abc import ABC, abstractmethod
from functools import wraps

import colorama

from coder.core.context import Message, Role
from coder.settings import FILE_IGNORE_PATTERN


class Tool(ABC):
    def get_confirmation(self, message: str) -> bool:
        """
        Get confirmation from the user.

        Args:
            message (str): The message to display to the user.
        Returns:
            bool: True if the user confirms, False otherwise.
        """
        response = input(f"\n{colorama.Style.RESET_ALL}{message} ([y]/n): ")
        return response.lower() == "y" or response == ""

    @abstractmethod
    def _execute(self, *args, **kwargs) -> str | tuple[str, str]:
        """
        Execute the tool with the given input and return a ContextElement.
        """
        pass

    def execute(self, *args, **kwargs) -> Message:
        """
        Execute the tool with the given input and return a ContextElement.
        """
        try:
            result = self._execute(*args, **kwargs)
            if isinstance(result, tuple):
                content, user_message = result
                user_message = f"[{self.__class__.__name__}] {user_message}"
            else:
                content = result
                user_message = ""
            return Message(
                role=Role.TOOL_RESULT,
                tool_name=self.__class__.__name__,
                content=content,
                metadata={"user_message": user_message} if user_message else {},
            )
        except Exception as e:
            return Message(
                role=Role.TOOL_RESULT,
                tool_name=self.__class__.__name__,
                content=f"Error executing tool '{self.__class__.__name__}': {str(e)}",
            )

    def to_callable(self):
        """
        Convert the tool class to a callable function.
        """

        @wraps(self._execute)
        def wrapper(*args, **kwargs):
            return self.execute(*args, **kwargs)

        wrapper.__name__ = self.__class__.__name__
        return wrapper


class FSTool(Tool):
    def __init__(self):
        super().__init__()
        self.current_wd = f"{os.getcwd()}/documents"

    def resolve_path(self, path: str | None) -> str:
        """
        Resolve a given path to an absolute path.

        Args:
            path (str | None): The path to resolve. If None, uses the current working directory.
        Returns:
            str: The resolved absolute path.
        """
        if path is None:
            path = self.current_wd

        # resolve linux home directory
        if path.startswith("~"):
            path = os.path.expanduser(path)
        # if path is relative, make it absolute
        if not os.path.isabs(path):
            path = os.path.join(self.current_wd, path)
        return os.path.abspath(path)

    def file_ignored(self, file_path: str) -> bool:
        """
        Check if a file should be ignored based on the ignore patterns.

        Args:
            file_path (str): The path to the file to check.
        Returns:
            bool: True if the file should be ignored, False otherwise.
        """
        # check if file matches ignore patterns
        return bool(FILE_IGNORE_PATTERN.search(file_path))
