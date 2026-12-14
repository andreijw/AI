"""A child process for tests/test_line_process.py: speaks JSON lines behind ``@line `` and misbehaves
when asked to. Run as ``python line_child.py START [MARKER]``; imports the standard library only."""

import json
import os
import subprocess
import sys
import time

FOREVER_S = 600


def say(message, prefix="@line "):
    sys.stdout.write(prefix + json.dumps(message) + "\n")
    sys.stdout.flush()


def answer(request, marker):
    do = request["do"]
    if do == "echo":
        say({"echo": request["value"]})
    elif do == "noise":
        print("engine banner")
        print("@lineage: not the prefix")
        say({"echo": "after noise"})
    elif do == "raw":
        sys.stdout.buffer.write(request["text"].encode("latin-1"))
        sys.stdout.flush()
    elif do == "hang":
        time.sleep(FOREVER_S)
    elif do == "late":
        time.sleep(request["seconds"])
        say({"reply": "late"})
    elif do == "exit":
        sys.stderr.write(request.get("stderr", ""))
        sys.stderr.flush()
        if "last words" in request:
            say(request["last words"])
        os._exit(request["code"])
    elif do == "close output":
        os.close(1)
        os.close(2)
        time.sleep(request["seconds"])
        os._exit(request["code"])
    elif do == "chatter":  # more than a pipe holds, on both streams
        for stream in (sys.stdout, sys.stderr):
            for number in range(5000):
                stream.write(f"chatter {number} {'x' * 60}\n")
            stream.flush()
        say({"reply": "still here"})
    elif do == "grandchild":  # it inherits this process's stdout and outlives it
        child = subprocess.Popen(
            [sys.executable, "-c", f"import time; time.sleep({FOREVER_S})"],
            start_new_session=request.get("own session", False),
        )
        say({"pid": child.pid})
    elif do == "close":
        with open(marker, "w", encoding="utf-8") as file:
            file.write("closed politely")
        sys.exit(0)


def main():
    start = sys.argv[1]
    marker = sys.argv[2] if len(sys.argv) > 2 else None
    if start == "silent":
        time.sleep(FOREVER_S)
    if start == "refuse":
        sys.stderr.write("no such arena\n")
        sys.exit(3)
    say({"hello": os.getpid()})
    if start == "deaf":  # never reads, so it notices neither a close line nor the end of its input
        time.sleep(FOREVER_S)
    while start == "deaf talker":  # answers without reading what it is asked
        time.sleep(0.3)
        say({"reply": "whatever"})
    for line in sys.stdin:
        answer(json.loads(line), marker)


if __name__ == "__main__":
    main()
