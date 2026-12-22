"""Non-secret controller settings. Read only the values each command needs."""
import os
import re

DEFAULT_IMAGE_PREFIX = "g4-basalt"


def setting(name, pattern, default=""):
    value = os.environ.get(name, default)
    if not re.fullmatch(pattern, value):
        raise ValueError(f"set {name} as described in cloud/README.md")
    return value


def project():
    return setting("PROJECT", r"[a-z][a-z0-9-]*[a-z0-9]")


def bucket():
    return setting("BUCKET", r"[a-z0-9][a-z0-9._-]+[a-z0-9]")


def reader():
    return setting("READER_SA", r"[a-zA-Z0-9._+-]+@[a-zA-Z0-9.-]+")


def owner():
    return setting("OWNER_LABEL", r"[a-z0-9_-]{1,63}", "g4-inference")


def image_prefix():
    # Allow room for "-prod-" and a pair tag of up to 30 characters.
    return setting("IMAGE_PREFIX", r"[a-z](?:[a-z0-9-]{0,25}[a-z0-9])?", DEFAULT_IMAGE_PREFIX)


def generations():
    return tuple(setting(f"DS41_GENERATION_{part}", r"[1-9][0-9]*") for part in ("01", "02"))
