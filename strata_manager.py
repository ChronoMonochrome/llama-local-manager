#!/usr/bin/env python3
from __future__ import annotations

import logging

from strata_manager.runtime import main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.getLogger("strata-manager").info("Остановка по Ctrl+C.")
    except Exception:
        logging.getLogger("strata-manager").exception(
            "Критическая ошибка Strata Manager."
        )
        raise
