"""``neurolens-api``: start the API + dashboard."""

from __future__ import annotations

import os


def main() -> None:
    import uvicorn

    uvicorn.run("neurolens.api.app:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
