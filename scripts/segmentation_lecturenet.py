"""Compatibility entry point for the LectureNet comparison and mask preview."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from easylecture.lecturenet import LectureNet, main

if __name__ == "__main__":
    main()
