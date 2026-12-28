"""操作画面を始める。  usage: uv run python -m app [--port 8765] [--no-open]"""
import argparse
import signal
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(description="手収穫の葡萄畑の、収穫と運搬の設計の操作画面（この PC だけで開けます）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="ブラウザを自動で開かない")
    a = ap.parse_args()
    from .server import Server
    try:
        server = Server(a.port)
    except OSError:
        raise SystemExit(f"ポート {a.port} は使えません。--port で別の番号を指定してください") from None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"操作画面: {url}   （止める時は Ctrl+C）", flush=True)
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
