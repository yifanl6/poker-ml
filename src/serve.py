"""Run the local app with either an existing database URL or a private PostgreSQL socket."""

from contextlib import contextmanager
import os
from pathlib import Path
import uvicorn


@contextmanager
def local_db(path):
    import pgserver

    path = Path(path).resolve()
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    server = pgserver.get_server(path)
    try:
        yield server.get_uri()
    finally:
        server.cleanup()


def serve():
    uvicorn.run("src.api:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")), access_log=False)


if __name__ == "__main__":
    if os.environ.get("DATABASE_URL"):
        serve()
    else:
        with local_db(Path(__file__).resolve().parents[1] / ".riverlens" / "postgres") as uri:
            os.environ["DATABASE_URL"] = uri
            serve()
