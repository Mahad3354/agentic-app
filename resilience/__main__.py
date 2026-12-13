"""py -m resilience          check the setup (no API call)
py -m resilience --live   1 real call (+ the same call again from the cache)"""

import sys

from .isolation import run_agent
from .wrapper import shared_client


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    g = shared_client()
    print(g)
    print(f"cache: {'on' if g.config.cache_enabled else 'off'} ({g.config.cache_dir})   log: {g.config.log_path}"
          f"   retries: {g.config.max_retries}")
    if not g.has_key:
        from .errors import SETUP_GUIDE

        print("\n" + SETUP_GUIDE)
        return 1
    if "--live" not in argv:
        return 0
    first = run_agent("healthcheck", g.generate_text, "Reply with the single word: OK", max_tokens=10)
    second = run_agent("healthcheck", g.generate_text, "Reply with the single word: OK", max_tokens=10)
    print(f"first call : {first.value if first.ok else first.message}")
    print(f"second call: {second.value if second.ok else second.message}  (from cache: {g.stats['cache_hits'] >= 1})")
    print(f"stats: {g.stats}")
    print("PASS" if first.ok and second.ok else "FAIL")
    return 0 if first.ok and second.ok else 1


if __name__ == "__main__":
    sys.exit(main())
