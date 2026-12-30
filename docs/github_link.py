import inspect
import os
import subprocess
import sys
from operator import attrgetter

REVISION_CMD = "git rev-parse --short HEAD"


def _get_git_revision():
    try:
        revision = subprocess.check_output(REVISION_CMD.split()).strip()
    except (subprocess.CalledProcessError, OSError):
        print("Failed to execute git to get revision")
        return None
    return revision.decode("utf-8")


def _linkcode_resolve(domain, info, package, url_fmt, revision):
    """Determine a link to online source for a class/method/function."""
    if revision is None:
        return
    if domain not in ("py", "pyx"):
        return
    if not info.get("module") or not info.get("fullname"):
        return

    class_name = info["fullname"].split(".")[0]
    module = __import__(info["module"], fromlist=[class_name])

    obj = None
    parts = info["fullname"].split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = attrgetter(".".join(parts[:i]))(module)
            break
        except AttributeError:
            continue
    if obj is None:
        return

    obj = inspect.unwrap(obj)

    try:
        fn = inspect.getsourcefile(obj)
    except Exception:
        fn = None
    if not fn:
        try:
            fn = inspect.getsourcefile(sys.modules[obj.__module__])
        except Exception:
            fn = None
    if not fn:
        return
    try:
        fn = os.path.relpath(fn, start=os.path.dirname(__import__(package).__file__))
    except ValueError:
        return None
    # Methods inherited from other packages are not part of this repository.
    if fn == os.pardir or fn.startswith(os.pardir + os.sep) or os.path.isabs(fn):
        return None
    fn = fn.replace(os.sep, "/")

    try:
        lineno = inspect.getsourcelines(obj)[1]
    except Exception:
        lineno = ""
    return url_fmt.format(revision=revision, package=package, path=fn, lineno=lineno)


def make_linkcode_resolve(package, url_fmt):
    """Returns a linkcode_resolve function for the given URL format."""
    revision = _get_git_revision()

    def linkcode_resolve(domain, info):
        return _linkcode_resolve(
            domain, info, package=package, url_fmt=url_fmt, revision=revision
        )

    return linkcode_resolve
