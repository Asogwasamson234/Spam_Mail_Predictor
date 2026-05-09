#!/usr/bin/env python
"""
Run the Spam Detection Web API.
This script starts the Flask web server for remote predictions.
"""

import os
import sys
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def main():
    parser = argparse.ArgumentParser(description='Run Spam Detection Web API')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000,
                        help='Port to listen on (default: 5000)')
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode')

    args = parser.parse_args()

    try:
        from web_api import run_with_host
        run_with_host(host=args.host, port=args.port, debug=args.debug)
    except ImportError:
        from src.web_api import run_with_host
        run_with_host(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()