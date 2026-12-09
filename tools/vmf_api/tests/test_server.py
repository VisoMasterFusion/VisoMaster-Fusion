"""A second server on the same port must fail (Windows SO_REUSEADDR trap)."""

import sys
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

server: Any = None
try:
    import server as _server  # needs PySide6 (portable Python)

    server = _server
except ImportError:  # pragma: no cover
    pass


@unittest.skipIf(server is None, "PySide6 missing: run with the portable Python")
class ExclusivePortTests(unittest.TestCase):
    def test_second_bind_refused(self):
        first = server._ExclusiveHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        try:
            port = first.server_address[1]
            with self.assertRaises(OSError):
                server._ExclusiveHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
        finally:
            first.server_close()

    def test_dispatcher_serializes_reentrant_jobs(self):
        import concurrent.futures

        disp = server._Dispatcher.__new__(server._Dispatcher)
        disp._busy = False
        disp._pending = server.deque()

        order: list[str] = []
        f1: concurrent.futures.Future = concurrent.futures.Future()
        f2: concurrent.futures.Future = concurrent.futures.Future()

        def job2():
            order.append("job2")
            return "r2"

        def job1():
            order.append("job1_start")
            disp._run((job2, f2))
            order.append("job1_end")
            return "r1"

        disp._run((job1, f1))
        self.assertEqual(order, ["job1_start", "job1_end", "job2"])
        self.assertEqual(f1.result(), "r1")
        self.assertEqual(f2.result(), "r2")


if __name__ == "__main__":
    unittest.main()
