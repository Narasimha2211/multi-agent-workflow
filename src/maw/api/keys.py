"""Creates an API key, and its workspace if needed. The key is printed once and cannot be shown again."""

from __future__ import annotations

import argparse
import sys

from sqlalchemy import Engine, insert, select
from sqlalchemy.dialects.postgresql import insert as upsert

from maw.api.auth import generate_key, hash_key
from maw.db.models import ApiKey, Workspace
from maw.db.session import create_sync_engine
from maw.schemas.enums import ApiKeyRole
from maw.settings import get_settings


def create_key(engine: Engine, *, workspace: str, role: ApiKeyRole, label: str) -> str:
    key = generate_key()
    with engine.begin() as conn:
        conn.execute(upsert(Workspace).values(name=workspace).on_conflict_do_nothing())
        workspace_id = conn.scalar(select(Workspace.id).where(Workspace.name == workspace))
        conn.execute(
            insert(ApiKey).values(workspace_id=workspace_id, key_hash=hash_key(key), label=label, role=role)
        )
    return key


def _name(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=_name)
    parser.add_argument("--role", required=True, type=ApiKeyRole, help="submitter or approver")
    parser.add_argument("--label", required=True, type=_name, help="who or what uses the key")
    args = parser.parse_args()
    key = create_key(
        create_sync_engine(get_settings()), workspace=args.workspace, role=args.role, label=args.label
    )
    print("Store this key now. It cannot be shown again.", file=sys.stderr)
    print(key)


if __name__ == "__main__":
    main()
