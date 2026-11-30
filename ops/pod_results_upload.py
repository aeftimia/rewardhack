"""Pod side of the laptop-independent backup: PUT one packed results file to a presigned S3 URL.

The URL is write-only for one object and was signed on the coordinator; no AWS credential reaches the pod.
Usage: pod_results_upload.py <file> <upload.json> <final|partial>. Never prints the URL or an S3 response body.
"""
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from pod_snapshot_upload import MAX_BYTES, SOCKET_TIMEOUT


def put(path, links, name):
    if time.time() >= links['expires_at']:
        raise ValueError('the upload links have expired with the session that signed them')
    url = urlsplit(links['urls'][name])
    if (url.scheme != 'https' or not url.hostname or not url.hostname.endswith('.amazonaws.com')
            or url.username or url.password or url.port not in (None, 443) or url.fragment):
        raise ValueError('unexpected upload destination')
    size = path.stat().st_size
    if not 0 < size <= MAX_BYTES:
        raise ValueError('the packed results are empty or exceed one PUT')
    connection = http.client.HTTPSConnection(url.hostname, timeout=SOCKET_TIMEOUT)
    try:
        connection.putrequest('PUT', url.path + '?' + url.query)
        connection.putheader('Content-Length', str(size))
        connection.endheaders()
        with path.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                connection.send(chunk)
        status = connection.getresponse().status
    finally:
        connection.close()
    if status != 200:
        raise RuntimeError(f'S3 upload returned HTTP {status}')
    return size


if __name__ == '__main__':
    sent = put(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} uploaded {sys.argv[3]} results: {sent} bytes', flush=True)
