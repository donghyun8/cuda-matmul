#!/usr/bin/env python3
"""Run a benchmark and retain its CSV, environment and complete diagnostics."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys


def command_text(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return result.stdout.strip() or result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return type(error).__name__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('build/matmul'))
    parser.add_argument('--sizes', default='4,16,32,64,128,256,512,1024')
    parser.add_argument('--tiles', default='8,16,32')
    parser.add_argument('--runs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.out or Path('results/runs') / timestamp
    output.mkdir(parents=True, exist_ok=False)
    command = [str(args.binary.resolve()), '--sizes', args.sizes, '--tiles', args.tiles,
               '--runs', str(args.runs), '--seed', str(args.seed)]
    metadata = {
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'command': command,
        'platform': platform.platform(),
        'processor': platform.processor(),
        'git_commit': command_text(['git', 'rev-parse', 'HEAD']),
        'git_status': command_text(['git', 'status', '--porcelain']),
        'nvcc': command_text(['nvcc', '--version']),
        'gpu': command_text(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                             '--format=csv,noheader']),
    }
    try:
        with (output / 'measurements.csv').open('w', encoding='utf-8', newline='') as csv:
            with (output / 'run.log').open('w', encoding='utf-8') as log:
                result = subprocess.run(command, stdout=csv, stderr=log, text=True)
        metadata['exit_code'] = result.returncode
    except OSError as error:
        metadata['exit_code'] = 1
        metadata['error'] = str(error)
    metadata['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    (output / 'environment.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(output)
    return metadata['exit_code']


if __name__ == '__main__':
    sys.exit(main())
