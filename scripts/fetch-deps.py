#!/usr/bin/env python3
"""Fetch immutable, checksum-verified dependencies. No package-manager side effects."""
import argparse, hashlib, json, pathlib, subprocess, urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
def download(url,path,sha):
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==sha:return
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.download')
    urllib.request.urlretrieve(url,temporary)
    if hashlib.sha256(temporary.read_bytes()).hexdigest()!=sha:raise RuntimeError('checksum mismatch: '+str(path))
    temporary.replace(path)
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',action='store_true');p.add_argument('--llama',action='store_true');a=p.parse_args();d=json.loads((ROOT/'dependencies.json').read_text())
    download('https://raw.githubusercontent.com/yhirose/cpp-httplib/v'+d['httplib']['version']+'/httplib.h',ROOT/'third_party/httplib.h',d['httplib']['sha256'])
    download('https://raw.githubusercontent.com/nlohmann/json/v'+d['json']['version']+'/single_include/nlohmann/json.hpp',ROOT/'third_party/json.hpp',d['json']['sha256'])
    if a.llama:
        path=ROOT/'third_party/llama.cpp';pin=d['llama_cpp']['commit']
        if not path.exists():
            subprocess.run(['git','clone','--no-checkout',d['llama_cpp']['repository'],str(path)],check=True)
            subprocess.run(['git','-C',str(path),'checkout','--detach',pin],check=True)
        actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
        if actual!=pin:raise RuntimeError('existing llama checkout differs; preserve it and use the pinned commit in a separate directory')
    if a.model:download(d['model']['url'],ROOT/'models/model.gguf',d['model']['sha256'])
if __name__=='__main__':main()
