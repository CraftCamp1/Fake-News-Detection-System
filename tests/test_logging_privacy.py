import logging

from fnd.app import _configure_logging


def test_third_party_search_loggers_do_not_emit_info(caplog):
    names = ("ddgs", "httpx", "primp")
    previous = {name: logging.getLogger(name).level for name in names}
    try:
        _configure_logging(debug=False)
        with caplog.at_level(logging.INFO):
            for name in names:
                logging.getLogger(name).info("query=secret claim")
            logging.getLogger("fnd.app").info("request ok")
        assert "secret claim" not in caplog.text
        assert "request ok" in caplog.text
    finally:
        for name, level in previous.items():
            logging.getLogger(name).setLevel(level)
