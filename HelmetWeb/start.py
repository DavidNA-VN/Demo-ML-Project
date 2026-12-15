from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from functools import partial
import socket
import webbrowser

if __name__ == "__main__":
    handler = partial(SimpleHTTPRequestHandler, directory=str(Path(__file__).resolve().parent))
    with ThreadingHTTPServer(("0.0.0.0", 8765), handler) as server:
        print("PC: http://localhost:8765")
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            print(f"Wi-Fi: http://{ip}:8765")
        webbrowser.open("http://localhost:8765")
        server.serve_forever()
