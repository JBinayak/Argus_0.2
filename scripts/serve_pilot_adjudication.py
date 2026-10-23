#!/usr/bin/env python3
"""Serve the two-video review folder on localhost with reliable video seeking."""
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
from pilot_adjudication import ROOT
from serve_who_review import ReviewHandler

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8789)
    args=parser.parse_args()
    folder=ROOT/'videos/review/pilot-adjudication-v1'
    if not (folder/'REVIEW.html').is_file(): raise SystemExit('Run scripts/build_pilot_adjudication.py first.')
    server=ThreadingHTTPServer(('127.0.0.1',args.port),partial(ReviewHandler,directory=str(folder)))
    print(f'Open http://127.0.0.1:{args.port}/REVIEW.html',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
