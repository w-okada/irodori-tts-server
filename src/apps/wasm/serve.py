"""Development server for the static Wasm app. No inference endpoints."""

import argparse
import ssl
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "build-web"


class Static(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="IPv4 address to bind")
    parser.add_argument("--cert", type=Path, help="HTTPS certificate chain (PEM)")
    parser.add_argument("--key", type=Path, help="HTTPS private key (PEM)")
    parser.add_argument("--port", type=int, default=18890)
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("HTTPS requires both --cert and --key")
    scheme = "http"
    with ThreadingHTTPServer((args.host, args.port), Static) as server:
        if args.cert:
            if args.key.resolve().is_relative_to(ROOT):
                parser.error("keep the private key outside build-web/")
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(args.cert, args.key)
            # Perform the TLS handshake on the request thread.
            server.socket = context.wrap_socket(
                server.socket, server_side=True, do_handshake_on_connect=False
            )
            scheme = "https"
        print(f"{scheme}://{args.host}:{server.server_port}/", flush=True)
        server.serve_forever()
