"""
Cola de trabajos en segundo plano, independiente de la sesión del navegador.

Si el celular se bloquea, se apaga o se cierra la pestaña, el trabajo sigue en el
servidor. El estado y el resultado se guardan en disco, así que al volver a abrir
la página (con el enlace ?foto=…, ?video=… o ?gif=…, o con el código) se ve el
progreso o se descarga el archivo terminado.

Este módulo NO se recarga con importlib.reload: mantiene una sola cola por servidor.
"""

from __future__ import annotations

import importlib
import json
import os
import queue
import secrets
import shutil
import tempfile
import threading
import time
import traceback

JOBS_DIR = os.path.join(tempfile.gettempdir(), "upscaler_jobs")
KEEP_HOURS = 24
_lock = threading.RLock()
# trabajos que esperan a un servidor externo (no usan CPU/GPU local): corren en paralelo
REMOTE_KINDS = {"genvideo"}


def _dir(jid: str) -> str:
    return os.path.join(JOBS_DIR, jid)


def _safe_id(jid: str) -> bool:
    return bool(jid) and jid.isalnum() and len(jid) <= 16


def read_state(jid: str) -> dict | None:
    if not _safe_id(jid):
        return None
    try:
        with open(os.path.join(_dir(jid), "state.json")) as f:
            return json.load(f)
    except Exception:
        return None


def write_state(jid: str, **upd) -> dict:
    with _lock:
        st = read_state(jid) or {}
        st.update(upd)
        st["updated"] = time.time()
        p = os.path.join(_dir(jid), "state.json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f)
        os.replace(tmp, p)
        return st


def job_path(jid: str, name: str) -> str:
    return os.path.join(_dir(jid), name)


def cleanup() -> None:
    if not os.path.isdir(JOBS_DIR):
        return
    limit = time.time() - KEEP_HOURS * 3600
    for jid in os.listdir(JOBS_DIR):
        st = read_state(jid)
        if st is None or st.get("updated", 0) < limit:
            shutil.rmtree(_dir(jid), ignore_errors=True)


def create(kind: str, owner: str, params: dict, input_name: str, input_bytes: bytes) -> str:
    cleanup()
    w = worker()
    jid = secrets.token_hex(4).upper()  # código corto de 8 caracteres
    os.makedirs(_dir(jid), exist_ok=True)
    ext = os.path.splitext(input_name)[1].lower() or ".bin"
    with open(job_path(jid, "input" + ext), "wb") as f:
        f.write(input_bytes)
    with open(job_path(jid, "params.json"), "w") as f:
        json.dump(params, f)
    write_state(jid, id=jid, kind=kind, owner=owner, status="queued", progress=0.0,
                msg="En cola…", created=time.time(), input=input_name,
                input_file="input" + ext)
    w.submit(jid, kind)
    return jid


def list_jobs(owner: str) -> list[dict]:
    if not os.path.isdir(JOBS_DIR):
        return []
    out = [s for j in os.listdir(JOBS_DIR) if (s := read_state(j)) and s.get("owner") == owner]
    return sorted(out, key=lambda s: s.get("created", 0), reverse=True)


def queue_position(jid: str) -> int:
    if not os.path.isdir(JOBS_DIR):
        return 0
    me = read_state(jid)
    if not me:
        return 0
    queued = [s for j in os.listdir(JOBS_DIR) if (s := read_state(j)) and s.get("status") == "queued"
              and s.get("kind") not in REMOTE_KINDS]
    return sum(1 for s in queued if s.get("created", 0) < me.get("created", 0))


def cancel(jid: str) -> None:
    st = read_state(jid)
    if st and st["status"] in ("queued", "running"):
        write_state(jid, cancel=True)


class Cancelled(Exception):
    pass


class _Worker:
    """Un solo hilo procesa los trabajos de uno en uno (la CPU/GPU no da para más)."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        os.makedirs(JOBS_DIR, exist_ok=True)
        # si el servidor se reinició, retomamos lo que quedó a medias
        pend = []
        for jid in os.listdir(JOBS_DIR):
            st = read_state(jid)
            if st and st.get("status") in ("queued", "running"):
                write_state(jid, status="queued", progress=0.0, msg="Reanudando tras reinicio…")
                pend.append(st)
        for st in sorted(pend, key=lambda s: s.get("created", 0)):
            self.submit(st["id"], st.get("kind"))
        self.t = threading.Thread(target=self._loop, daemon=True, name="upscaler-worker")
        self.t.start()

    def submit(self, jid: str, kind: str):
        if kind in REMOTE_KINDS:
            threading.Thread(target=self._run, args=(jid,), daemon=True, name=f"remote-{jid}").start()
        else:
            self.q.put(jid)

    def _loop(self):
        while True:
            jid = self.q.get()
            try:
                self._run(jid)
            except Exception:
                pass
            finally:
                self.q.task_done()

    def _run(self, jid: str):
        with _lock:  # reserva atómica: un trabajo nunca se ejecuta dos veces a la vez
            st = read_state(jid)
            if not st or st.get("status") != "queued":
                return
            if st.get("cancel"):
                write_state(jid, status="cancelled", msg="Cancelado")
                return
            write_state(jid, status="running", started=st.get("started") or time.time(), msg="Empezando…")
        with open(job_path(jid, "params.json")) as f:
            params = json.load(f)

        last = [0.0]

        def progress(p: float, msg: str):
            now = time.time()
            if now - last[0] > 0.7 or p >= 1:
                last[0] = now
                s = write_state(jid, progress=float(max(0, min(1, p))), msg=msg)
                if s.get("cancel"):
                    raise Cancelled()

        try:
            pipelines = importlib.import_module("pipelines")
            result = pipelines.RUNNERS[st["kind"]](jid, job_path(jid, st["input_file"]), params, progress)
            write_state(jid, status="done", progress=1.0, msg="¡Listo!", result=result,
                        finished=time.time())
        except Cancelled:
            write_state(jid, status="cancelled", msg="Cancelado")
        except Exception as ex:
            write_state(jid, status="error", msg=str(ex)[:500], trace=traceback.format_exc()[-4000:])


_worker: _Worker | None = None


def worker() -> _Worker:
    global _worker
    with _lock:
        if _worker is None or not _worker.t.is_alive():
            _worker = _Worker()
    return _worker
