#!/usr/bin/env python3
"""Launch the standalone FLiTo_HIP local 3D Gaussian Splatting web studio."""
import argparse
from pathlib import Path
from backend.server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='Bind address (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8790, help='HTTP port (default: 8790)')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'data',
                        help='Directory for SQLite database and generated 3D assets')
    parser.add_argument('--idle-seconds', type=int, default=600,
                        help='Unload resident GPU models after N seconds idle (default: 600)')
    args = parser.parse_args()
    serve(host=args.host, port=args.port, data_dir=args.data, idle_seconds=args.idle_seconds)


if __name__ == '__main__':
    main()
