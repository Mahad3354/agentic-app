from .gemini import make_generator

def main():
    try:
        response = make_generator()('Reply with OK only.')
        if not response or response.strip().upper() != 'OK':
            raise RuntimeError('Unexpected response')
        print('Google AI API healthcheck: PASS')
        return 0
    except Exception as exc:
        print('Google AI API healthcheck: FAIL (' + type(exc).__name__ + ')')
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
