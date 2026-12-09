"""py -m grounding_check            show the settings (no API call)
py -m grounding_check --live     also check 2 sample answers with the real Gemini API (2 calls)
"""

import argparse
import sys

from .config import GroundingConfig, GroundingConfigError
from .display import present_answer, status_line

SAMPLE_CHUNKS = [{"chunk_id": "demo_p1_c0", "document_name": "Computer Networks.pdf", "page_number": 1,
                  "text": "TCP opens a connection with a three-way handshake: the client sends SYN, the server replies "
                          "SYN-ACK, and the client answers ACK. TCP is reliable and delivers bytes in order."}]
SAMPLES = ["TCP opens a connection with a three-way handshake: SYN, SYN-ACK, ACK [Page 1].",
           "TCP was designed by NASA in 1990 to send video to the Moon."]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="grounding_check")
    parser.add_argument("--live", action="store_true", help="make 2 real Gemini verification calls")
    args = parser.parse_args(argv)
    try:
        config = GroundingConfig.from_env()
    except GroundingConfigError as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"GROUNDING_CHECK  = {'on' if config.enabled else 'off'}")
    print(f"GROUNDING_GEMINI = {config.gemini_mode}")
    print(f"QUIZ_VERIFY      = {config.quiz_mode}")
    if not args.live:
        return 0
    from dataclasses import replace

    from .verifier import checker_from_settings

    checker = checker_from_settings(config=replace(config, enabled=True, gemini_mode="always"))
    ok = True
    for answer, expected in zip(SAMPLES, ("Grounded", "Not grounded")):
        result = checker.check_answer(answer, SAMPLE_CHUNKS)
        print(f"\n{present_answer(answer, result)}\n  -> {status_line(result)} [{result.method}, {result.gemini_calls} call]")
        ok &= result.status == expected
    print("\nPASS" if ok else "\nFAIL: unexpected status (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
