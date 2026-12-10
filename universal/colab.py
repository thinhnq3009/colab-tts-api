"""Run the selected Colab worker with application logs exported to Sentry."""

import logging
import os

import sentry_sdk
from sentry_sdk.integrations.logging import SentryLogsHandler


def main():
    mode = os.environ["WORKER_MODE"]
    sentry_sdk.init(
        dsn=os.environ["SENTRY_DSN"],
        enable_logs=True,
        default_integrations=False,
        send_default_pii=False,
        environment="colab",
        release=os.environ.get("UAI_SOURCE_REVISION"),
    )
    sentry_sdk.set_tag("worker_mode", mode)
    handler = SentryLogsHandler(level=logging.INFO)
    for name in ("worker", "universal"):
        logging.getLogger(name).addHandler(handler)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("universal.colab")
    try:
        log.info("worker_start mode=%s", mode)
        if mode == "live":
            from worker.__main__ import main as serve
        elif mode == "batch":
            from universal.__main__ import main as serve
        else:
            raise ValueError("Invalid WORKER_MODE")
        code = serve()
        log.log(logging.ERROR if code else logging.INFO, "worker_exit code=%s", code)
        return code
    except Exception as error:
        log.error("worker_start_failed kind=%s", type(error).__name__)
        raise
    finally:
        sentry_sdk.flush(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
