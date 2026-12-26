"""Child of mrun.py: run pytest in-process with ONE module's source replaced in memory (the repo is never written).

    python child.py <module.dotted.name> <real_path> <mutated_source_file> -- <pytest args...>
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

sys.dont_write_bytecode = True
name, real, mut = sys.argv[1], sys.argv[2], sys.argv[3]
args = sys.argv[sys.argv.index("--") + 1:]
SRC = open(mut, encoding="utf-8").read()


class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):                      # no .pyc read or write: compile the mutated text
        return compile(SRC, self.path, "exec")

    def get_data(self, path):
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(real)):
            return SRC.encode("utf-8")
        return super().get_data(path)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == name:
            return importlib.util.spec_from_file_location(fullname, real, loader=Loader(fullname, real))
        return None


sys.meta_path.insert(0, Finder())
import pytest  # noqa: E402

rc = pytest.main(args)
m = sys.modules.get(name)
ok = m is not None and isinstance(m.__spec__.loader, Loader)
print(f"MUTANT_INSTALLED={ok}")
sys.exit(int(rc) if ok else 99)
