_MAJOR = "0"
_MINOR = "1"
_PATCH = "0"
_SUFFIX = ""

VERSION_SHORT = f"{_MAJOR}.{_MINOR}"
VERSION = f"{_MAJOR}.{_MINOR}.{_PATCH}{_SUFFIX}"


if __name__ == "__main__":
    import sys

    print(VERSION_SHORT if sys.argv[-1] == "short" else VERSION)
