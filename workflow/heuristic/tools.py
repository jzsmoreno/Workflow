"""Utilities to split large files and recombine them into arrays."""

import glob
import os

import numpy as np
from numpy import loadtxt


def recombine_and_split(pattern):
    """
    Recombine part files matching a pattern and load them as an array.

    Parameters
    ----------
    - pattern: str, glob pattern matching the part files

    Returns
    -------
    - list of lists or None: file content as rows, or None on error
    """
    try:
        # Get the list of files matching the pattern
        part_files = glob.glob(pattern)

        # Verify that files were found
        if not part_files:
            print(f"No files found matching pattern {pattern}")
            return None
        input_file = pattern.replace("_part_*", "")
        recombine_files(pattern, input_file)

        # Convert the file content to a NumPy array
        combined_array = loadtxt(input_file)

        return combined_array.tolist()

    except Exception as e:
        print(f"Error while recombining the files: {e}")
        return None


def _part_number(path):
    """Extract the numeric suffix of a '*_part_N' file name (numeric sort)."""
    stem = os.path.basename(path).rsplit("_part_", 1)[-1]
    try:
        return int(stem)
    except ValueError:
        return 0


def split_file(input_file, chunk_size):
    """
    Split a file into parts of a given size in bytes.

    Parameters
    ----------
    - input_file: str, path of the file to split
    - chunk_size: int, maximum size of each part in bytes

    Returns
    -------
    - None: creates files named input_file_part_N beside the original
    """
    with open(input_file, "r") as f:
        part_num = 0
        while True:
            # Read a chunk of the specified size
            chunk = f.read(chunk_size)
            if not chunk:
                break  # No more content left
            # Write the chunk to a separate part file
            with open(f"{input_file}_part_{part_num}", "w") as part_file:
                part_file.write(chunk)
            part_num += 1


def recombine_files(pattern, output_file):
    """
    Recombine part files matching a pattern into a single output file.

    Parameters
    ----------
    - pattern: str, glob pattern matching the part files
    - output_file: str, path of the recombined output file

    Returns
    -------
    - None: writes the recombined file to output_file
    """
    try:
        # Get the list of files matching the pattern
        part_files = glob.glob(pattern)

        # Verify that files were found
        if not part_files:
            print(f"No files found matching pattern {pattern}")
            return

        # Sort numerically (string sort would place part_10 before part_2)
        part_files.sort(key=_part_number)

        # Open the output file in write mode
        with open(output_file, "w") as output:
            for part_file in part_files:
                with open(part_file, "r") as part:
                    output.write(part.read())

        print(f"Recombined file saved to {output_file}")

    except Exception as e:
        print(f"Error while recombining the files: {e}")


if __name__ == "__main__":
    input_file = "heuristic/evalu.txt"
    # Define the pattern that matches your part files
    pattern = "heuristic/evalu.txt_part_*"  # Adjust the pattern to your part file names

    split_file(input_file, 50 * 1024 * 1024)  # Split into 50MB parts

    # Get the recombined content as a list of lines
    combined_lines_list = recombine_and_split(pattern)

    # Debugging: check how many lines were combined
    print(f"Total lines combined: {len(combined_lines_list)}")

    breakpoint()
