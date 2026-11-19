from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from alembic.config import Config
from alembic import command
import os

# Paths — both async (runtime) and sync (Alembic)
_DB_FILE = os.environ.get(
    "MLLAB_DB_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "mllab.db")
)
DATABASE_URL      = f"sqlite+aiosqlite:///{_DB_FILE}"
SYNC_DATABASE_URL = f"sqlite:///{_DB_FILE}"

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


class Base(DeclarativeBase):
    pass


def run_migrations() -> None:
    """Apply any pending Alembic migrations on startup."""
    alembic_cfg_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "alembic.ini"
    )
    alembic_cfg = Config(alembic_cfg_path)
    command.upgrade(alembic_cfg, "head")


async def get_session():
    """FastAPI dependency — yields an async DB session."""
    async with AsyncSessionLocal() as session:
        yield session
