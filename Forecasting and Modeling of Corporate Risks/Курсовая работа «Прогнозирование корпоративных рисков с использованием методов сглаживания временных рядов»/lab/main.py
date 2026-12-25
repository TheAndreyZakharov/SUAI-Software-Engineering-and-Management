"""Один запуск всей практической части. Результаты перезаписываются по прежним именам."""
import contextlib
import hashlib
import importlib.metadata
import platform
import runpy
import sys
import time
import unittest
from datetime import datetime, timezone
from lib.common import ROOT, RESULTS, RAW, CONFIG, write_json

SCRIPTS = ["2-1-podgotovka-dannyh.py", "2-2-sglazhivanie.py",
           "2-3-prognozirovanie.py", "2-4-sravnenie-metodov.py"]


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams: stream.write(text)
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    RESULTS.mkdir(exist_ok=True)
    start = time.monotonic()
    state = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
             "python": sys.version, "interpreter": sys.executable, "platform": platform.platform(),
             "config": CONFIG,
             "packages": {p:importlib.metadata.version(p) for p in ["numpy","pandas","matplotlib","scipy","statsmodels"]}}
    write_json(RESULTS/"00-zapusk.json", state)
    documents = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                 for p in ["8524MK_Zakharov.docx", "задание.docx", "метод._указ._КР.pdf"] if (ROOT/p).exists()}
    sources = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.glob("*.csv")}
    try:
        with (RESULTS/"00-zhurnal-zapuska.txt").open("w",encoding="utf-8") as log:
            with contextlib.redirect_stdout(Tee(sys.stdout,log)), contextlib.redirect_stderr(Tee(sys.stderr,log)):
                print("SBER · расчёт практической части 2.1–2.4")
                for script in SCRIPTS:
                    runpy.run_path(str(ROOT/script),run_name="__main__")
                suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_*.py")
                check = unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
                if not check.wasSuccessful(): raise RuntimeError("Проверки расчётов не пройдены")
                for path,digest in documents.items():
                    if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
                        raise RuntimeError(f"Изменился исходный документ: {path}")
                for filename,digest in sources.items():
                    if hashlib.sha256((RAW/filename).read_bytes()).hexdigest() != digest:
                        raise RuntimeError(f"Изменился исходный CSV: {filename}")
                state.update(status="success", tests_run=check.testsRun,
                             unchanged_documents=list(documents), unchanged_source_files=len(sources))
                print("Готово. Галерея: results/index.html; таблицы и выводы: results/2-1…2-4.")
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        state["elapsed_seconds"] = round(time.monotonic()-start,2)
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state["generated_files"] = [str(p.relative_to(ROOT)) for p in sorted(RESULTS.rglob("*")) if p.is_file()]
        write_json(RESULTS/"00-zapusk.json",state)


if __name__ == "__main__":
    main()
