import os


def count_file_lines(file_path: str) -> str:
    """
    Count the number of lines in a file.

    Args:
        file_path (str): The path to the file.
    Returns:
        str: A message with the number of lines in the file.
    """
    try:
        with open(file_path, "r") as f:
            return f"Lines: {sum(1 for _ in f)}"
    except Exception:
        return "Could not count lines (file may be binary or unreadable)."


def get_file_info(file_path: str, file_name: str):
    file_path = os.path.join(file_path, file_name)
    result = ""
    if os.path.isfile(file_path):
        result = f"{file_name} - File, Size: {os.path.getsize(file_path)} bytes, {count_file_lines(file_path)}"
    elif os.path.isdir(file_path):
        result = f"{file_name} - Directory ({len(os.listdir(file_path))} items)"
    else:
        result = f"{file_name} - Other"
    return result
