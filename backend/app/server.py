import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

def _configure_app_logging() -> None:
    """Send the app's own log lines (the `app` loggers) to stderr, i.e. the journal.

    Nothing configured logging before, so only warnings reached the journal
    through Python's fallback handler, and the INFO lines (a model step's
    done_reason, a heal skipped, keyword-only search) were dropped.
    LOG_LEVEL changes the level.
    """
    log = logging.getLogger("app")
    if log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    log.propagate = False


_configure_app_logging()

from .add_langgraph_route import add_langgraph_route  # noqa: E402
from .chats import store as chat_store
from .chats.routes import make_chats_router
from .documents import store as document_store
from .documents.routes import router as documents_router
from .cloud import usage as cloud_usage
from .cloud.routes import router as cloud_router
from .images import store as image_store
from .models import selection as model_selection
from .models import selection_store
from .references import store as reference_store
from .references.routes import router as references_router
from .images.routes import router as images_router
from .langgraph.agent import build_graph
from .models.routes import router as models_router
from .tools.mcp.loader import connect_mcp_servers

load_dotenv()

checkpointer_pool = None
checkpointer = None


def make_checkpointer_pool(database_url: str) -> AsyncConnectionPool:
    """Connections for the checkpointer, checked before each use.

    Not AsyncPostgresSaver.from_conn_string: that holds one connection for the
    life of the process and never reopens it. Seen live when unattended-upgrades
    restarted PostgreSQL - the connection was terminated, and every chat turn
    after that failed with "the connection is closed" until the backend was
    restarted. The pool's check replaces a dead connection with a new one.

    The connection settings are the ones from_conn_string uses, which the saver
    relies on: autocommit for its writes, no prepared statements, dict rows.
    """
    return AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=int(os.getenv("CHECKPOINTER_POOL_SIZE", "5")),
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=AsyncConnectionPool.check_connection,
        open=False,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global checkpointer_pool, checkpointer

    # Register tools from configured MCP servers before the graph is built.
    await connect_mcp_servers()

    database_url = os.environ.get("DATABASE_URL")
    if database_url:
        checkpointer_pool = make_checkpointer_pool(database_url)
        await checkpointer_pool.open(wait=True)
        checkpointer = AsyncPostgresSaver(conn=checkpointer_pool)
        await checkpointer.setup()
        graph = build_graph(checkpointer=checkpointer)
    else:
        graph = build_graph()

    # Document and chat-registry tables, alongside the checkpointer's. Both
    # are no-ops without DATABASE_URL, so startup degrades rather than failing.
    await document_store.setup()
    await chat_store.setup()
    # After the chat registry: chat_images references chat_threads.
    await image_store.setup()
    await reference_store.setup()
    await cloud_usage.setup()
    # The chat model chosen before this restart (models/selection_store.py).
    await selection_store.setup()
    await model_selection.restore()

    add_langgraph_route(app, graph, "/api/chat")
    # Registered here rather than at import: the history endpoint reads the
    # compiled graph's state, and the graph does not exist until now.
    app.include_router(make_chats_router(graph, checkpointer))

    try:
        yield
    finally:
        if checkpointer_pool is not None:
            await checkpointer_pool.close()


app = FastAPI(lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def log_rejected_request(request: Request, exc: RequestValidationError):
    """Log why a request was rejected (422), then answer as FastAPI would.

    Only where and what kind of error - never the input, which holds the
    user's messages. A rejected chat request makes the browser drop the
    message just sent, and without this line the log said only "422".
    """
    errors = exc.errors()
    logging.getLogger(__name__).warning(
        "rejected %s %s: %d validation error(s), first: %s",
        request.method, request.url.path, len(errors),
        "; ".join(f"{'.'.join(str(p) for p in e.get('loc', ()))} {e.get('type')}" for e in errors[:3]))
    return await request_validation_exception_handler(request, exc)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Registered at import rather than in the lifespan: unlike /api/chat, these
# routes do not depend on the graph.
app.include_router(documents_router)
app.include_router(models_router)
app.include_router(images_router)
app.include_router(references_router)
app.include_router(cloud_router)

def bind_host() -> str:
    """The address the backend listens on.

    Loopback by default: the browser never calls the backend directly - the
    Next.js server proxies to it at 127.0.0.1:8000 - and the backend has no
    login of its own, so listening on the LAN only let other hosts go around
    the frontend (and, once published, around the login proxy in front of it).
    Set BACKEND_HOST=0.0.0.0 for a setup where the frontend runs elsewhere.
    """
    return os.getenv("BACKEND_HOST", "127.0.0.1")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=bind_host(), port=8000)
