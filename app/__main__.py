"""操作画面を始める。  usage: uv run python -m app [--port 8765] [--no-open]"""
import argparse
import signal
import webbrowser

from .text import msg, say, terminal_lang


def main() -> None:
    lang = terminal_lang()
    ap = argparse.ArgumentParser(prog="python -m app", description=say(msg("cli.about"), lang))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help=say(msg("cli.no_open"), lang))
    a = ap.parse_args()
    from .server import Server
    try:
        server = Server(a.port)
    except OSError:
        raise SystemExit(say(msg("cli.port_used", port=a.port), lang)) from None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    url = f"http://127.0.0.1:{server.server_port}/"
    print(say(msg("cli.ready", url=url), lang), flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.jobs.close()
        server.server_close()


if __name__ == "__main__":
    main()
