#!/usr/bin/env python3
"""Verify artifacts, prepare <=1 GiB Git LFS parts, or restore large originals.

No subcommand contacts a remote or publishes files. Original checkpoint bytes
are preserved; splitting changes only their Git transport representation.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

BUFFER = 8 * 1024**2
DEFAULT_THRESHOLD = 1_900_000_000
DEFAULT_PART_BYTES = 1024**3


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(BUFFER),b''):h.update(data)
    return h.hexdigest()


def safe_path(root,relative):
    rel=Path(relative)
    if rel.is_absolute() or '..' in rel.parts:raise ValueError(f'Unsafe artifact path: {relative}')
    path=root/rel
    if not path.resolve().is_relative_to(root):raise ValueError(f'Artifact escapes repository: {relative}')
    return path


def load_records(root):
    return json.loads((root/'artifact_manifest.json').read_text())['files']


def local_lfs_media(root):
    environment=subprocess.check_output(['git','-C',str(root),'lfs','env'],text=True)
    values=[line.split('=',1)[1] for line in environment.splitlines() if line.startswith('LocalMediaDir=')]
    if len(values)!=1:raise RuntimeError('Unable to locate the configured local LFS object store')
    path=Path(values[0])
    return path if path.is_absolute() else root/path


def transport_parts(root):
    index=json.loads((root/'large_file_parts.json').read_text());parts={}
    for original in index['files']:
        if Path(original['path']).parts[0] not in {'datasets','checkpoints'}:raise ValueError('Unexpected original namespace')
        if len(original['sha256'])!=64 or any(c not in '0123456789abcdef' for c in original['sha256']):raise ValueError('Invalid original hash')
        for part in original['parts']:
            if len(part['sha256'])!=64 or any(c not in '0123456789abcdef' for c in part['sha256']):raise ValueError('Invalid part hash')
            if not isinstance(part['bytes'],int) or part['bytes']<=0:raise ValueError('Invalid part size')
            if not Path(part['path']).is_relative_to('artifact_parts'):raise ValueError('Unexpected transport path')
            safe_path(root,part['path'])
            if part['path'] in parts and parts[part['path']]!=part:raise ValueError('Conflicting part metadata')
            parts[part['path']]=part
    return index,list(parts.values())


def check_transport(root):
    _,parts=transport_parts(root)
    missing=[p['path'] for p in parts if not safe_path(root,p['path']).is_file() or safe_path(root,p['path']).stat().st_size!=p['bytes']]
    result={'status':'ready' if not missing else 'deferred','parts':len(parts),'missing_or_unhydrated':len(missing),'examples':missing[:5],
            'prepare_command':'python tools/manage_artifacts.py prepare-lfs'}
    print(json.dumps(result,indent=2),flush=True)
    return result


def compact_lfs(root,apply=False,workers=4):
    """Drop only indexed, reproducible transport copies; keep all originals."""
    index,parts=transport_parts(root);media=local_lfs_media(root)
    if not media.resolve().is_relative_to(root.resolve()):raise ValueError('Refusing to clean an external/shared LFS store')
    paths=[safe_path(root,p['path']) for p in parts]
    paths += [media/p['sha256'][:2]/p['sha256'][2:4]/p['sha256'] for p in parts]
    existing={p for p in paths if p.exists() or p.is_symlink()}
    originals_set={safe_path(root,row['path']).resolve() for row in index['files']}
    if any(p.resolve() in originals_set for p in existing):raise ValueError('Transport overlaps an original artifact')
    inodes={}
    for p in existing:
        if p.is_symlink() or not p.is_file():raise ValueError(f'Unexpected transport entry: {p}')
        s=p.stat();inodes[(s.st_dev,s.st_ino)]=s.st_blocks*512
    result={'status':'plan','transport_paths':len(existing),'reclaimable_bytes':sum(inodes.values()),'original_files_removed':0}
    if not apply or not existing:
        if apply:result['status']='already_compact'
        print(json.dumps(result,indent=2),flush=True);return result
    # Verify every distinct source inode before unlinking a single transport file.
    originals={}
    for row in index['files']:
        p=safe_path(root,row['path'])
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=row['bytes']:raise RuntimeError(f'Original unavailable: {p}')
        s=p.stat();key=(s.st_dev,s.st_ino)
        if key in originals and originals[key][1]!=row['sha256']:raise RuntimeError('Conflicting original hashes')
        originals[key]=(p,row['sha256'])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(digest,p):(p,expected) for p,expected in originals.values()}
        for future in as_completed(futures):
            p,expected=futures[future]
            if future.result()!=expected:raise RuntimeError(f'Original hash differs; transport preserved: {p}')
    for p in existing:p.unlink()
    for base in [root/'artifact_parts',media]:
        if not base.is_dir():continue
        for directory,dirs,files in os.walk(base,topdown=False):
            try:Path(directory).rmdir()
            except OSError:pass
    result.update(status='compacted',verified_original_inodes=len(originals),
                  unindexed_lfs_objects_preserved=True,regenerate_command='python tools/manage_artifacts.py prepare-lfs')
    print(json.dumps(result,indent=2),flush=True)
    return result


def managed_block(path,begin,end,content):
    text=path.read_text() if path.exists() else ''
    if begin in text:
        start=text.index(begin)
        finish=text.index(end,start)+len(end)
        text=text[:start]+text[finish:]
    path.write_text(text.rstrip()+'\n\n'+begin+'\n'+content.rstrip()+'\n'+end+'\n')


def verify(root,full=False):
    records=load_records(root);errors=[];total=0
    for row in records:
        p=safe_path(root,row['path'])
        if not p.is_file() or p.is_symlink():errors.append(f'Missing or linked artifact: {row["path"]}');continue
        total+=p.stat().st_size
        if p.stat().st_size!=row['bytes']:errors.append(f'Size mismatch: {row["path"]}')
        elif full and digest(p)!=row['sha256']:errors.append(f'SHA-256 mismatch: {row["path"]}')
    print(json.dumps({'status':'pass' if not errors else 'fail','files':len(records),'gib':round(total/1024**3,2),'hashes_rechecked':full,'errors':errors},indent=2),flush=True)
    if errors:raise SystemExit(1)


def prepare_lfs(root,threshold=DEFAULT_THRESHOLD,part_bytes=DEFAULT_PART_BYTES,workers=4):
    if not 0<part_bytes<=threshold<2_000_000_000:raise ValueError('Use positive parts <= threshold < 2 GB')
    subprocess.run(['git','-C',str(root),'lfs','install','--local'],check=True)
    media_dir=local_lfs_media(root)
    records=load_records(root)
    oversized=[r for r in records if r['bytes']>threshold]
    index={'schema':1,'threshold_bytes':threshold,'part_bytes':part_bytes,'files':[],'transport':'Git LFS parts; original large files remain available locally and are excluded from Git.'}
    previous={}
    index_path=root/'large_file_parts.json'
    if index_path.exists():previous={r['path']:r for r in json.loads(index_path.read_text())['files']}
    by_content={}
    groups={}
    for row in oversized:groups.setdefault(row['sha256'],[]).append(row)
    previous_by_content={row['sha256']:row for row in previous.values()}
    started=time.monotonic()

    def split_one(row):
        source=safe_path(root,row['path'])
        if not source.is_file() or source.stat().st_size!=row['bytes']:raise RuntimeError(f'Missing/changed original: {source}')
        cached=previous.get(row['path']) or previous_by_content.get(row['sha256'])
        if cached and all(safe_path(root,p['path']).is_file() and safe_path(root,p['path']).stat().st_size==p['bytes'] for p in cached['parts']):
            parts=cached['parts']
            for part in parts:
                if digest(safe_path(root,part['path']))!=part['sha256']:raise RuntimeError(f'Existing part differs: {part["path"]}')
        else:
            parts=[];remaining=row['bytes'];whole=hashlib.sha256()
            with source.open('rb') as reader:
                for part_no in range(math.ceil(row['bytes']/part_bytes)):
                    relative=f'artifact_parts/{row["sha256"][:2]}/{row["sha256"]}/part-{part_no:05d}'
                    length=min(part_bytes,remaining);h=hashlib.sha256()
                    # The official clean filter streams directly into the local LFS
                    # object store. No extra full checkpoint/chunk copy is needed.
                    process=subprocess.Popen(['git','-C',str(root),'lfs','clean','--',relative],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                    chunk_remaining=length
                    try:
                        while chunk_remaining:
                            data=reader.read(min(BUFFER,chunk_remaining))
                            if not data:raise RuntimeError(f'Truncated source: {source}')
                            h.update(data);whole.update(data);process.stdin.write(data);chunk_remaining-=len(data)
                        process.stdin.close()
                        output=process.stdout.read().decode();stderr=process.stderr.read().decode()
                        if process.wait()!=0:raise RuntimeError(f'LFS clean failed: {stderr}')
                    except BaseException:
                        process.kill();process.wait();raise
                    finally:
                        for stream in (process.stdin,process.stdout,process.stderr):
                            if stream is not None and not stream.closed:stream.close()
                    oid=h.hexdigest()
                    if f'oid sha256:{oid}' not in output or f'size {length}' not in output:raise RuntimeError('Invalid LFS pointer returned by clean filter')
                    object_path=media_dir/oid[:2]/oid[2:4]/oid
                    if digest(object_path)!=oid:raise RuntimeError(f'LFS object failed verification: {oid}')
                    part=safe_path(root,relative);part.parent.mkdir(parents=True,exist_ok=True)
                    if part.exists():
                        if part.stat().st_size!=length or digest(part)!=oid:raise RuntimeError(f'Existing part differs: {part}')
                    else:
                        # Only immutable, newly generated transport chunks are linked.
                        # Original datasets/checkpoints and their sources are independent.
                        try:os.link(object_path,part)
                        except FileExistsError:
                            if part.stat().st_size!=length or digest(part)!=oid:raise RuntimeError(f'Concurrent part differs: {part}')
                    parts.append({'path':relative,'bytes':length,'sha256':oid})
                    remaining-=length
            if whole.hexdigest()!=row['sha256']:raise RuntimeError(f'Original changed since collection: {row["path"]}')
        return parts

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(split_one,rows[0]):oid for oid,rows in groups.items()}
        for future in as_completed(futures):
            oid=futures[future];parts=future.result();by_content[oid]=parts
            for row in groups[oid]:
                index['files'].append({'path':row['path'],'bytes':row['bytes'],'sha256':oid,'parts':parts})
            temporary=index_path.with_suffix('.json.mavla-partial')
            temporary.write_text(json.dumps(index,indent=2)+'\n');os.replace(temporary,index_path)
            print(json.dumps({'stage':'prepare_lfs','file':len(index['files']),'total_files':len(oversized),'path':groups[oid][0]['path'],'parts':len(parts),'elapsed_s':round(time.monotonic()-started)}),flush=True)
    lines=['!/datasets/','!/datasets/**','!/checkpoints/','!/checkpoints/**','!/artifact_parts/','!/artifact_parts/**', '# Reconstructed large originals are local files; upload their parts instead.']
    for row in oversized:
        pattern=row['path'].replace('\\','\\\\').replace(' ','\\ ').replace('[','\\[').replace('*','\\*').replace('?','\\?')
        lines.append('/'+pattern)
    managed_block(root/'.gitignore','# BEGIN MAVLA ARTIFACTS','# END MAVLA ARTIFACTS','\n'.join(lines))
    managed_block(root/'.gitattributes','# BEGIN MAVLA LFS','# END MAVLA LFS','datasets/** filter=lfs diff=lfs merge=lfs -text\ncheckpoints/** filter=lfs diff=lfs merge=lfs -text\nartifact_parts/** filter=lfs diff=lfs merge=lfs -text')
    print(json.dumps({'stage':'complete','oversized_originals':len(oversized),'unique_oversized_contents':len(by_content),'part_bytes':part_bytes,'github_upload_performed':False},indent=2),flush=True)


def restore(root):
    index=json.loads((root/'large_file_parts.json').read_text())
    for row in index['files']:
        original=safe_path(root,row['path'])
        if original.exists():
            if original.stat().st_size==row['bytes'] and digest(original)==row['sha256']:continue
            raise RuntimeError(f'Existing original differs; preserving it: {original}')
        original.parent.mkdir(parents=True,exist_ok=True)
        tmp=original.with_name(original.name+'.mavla-restore-partial')
        h=hashlib.sha256();written=0
        with tmp.open('xb') as writer:
            for part in row['parts']:
                path=safe_path(root,part['path']);ph=hashlib.sha256();size=0
                with path.open('rb') as reader:
                    for data in iter(lambda:reader.read(BUFFER),b''):
                        writer.write(data);h.update(data);ph.update(data);size+=len(data);written+=len(data)
                if size!=part['bytes'] or ph.hexdigest()!=part['sha256']:raise RuntimeError(f'Missing or corrupt LFS part: {path}; run git lfs pull first')
        if written!=row['bytes'] or h.hexdigest()!=row['sha256']:raise RuntimeError(f'Restored checkpoint hash mismatch: {original}')
        os.replace(tmp,original)
        print(f'Restored {row["path"]}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('verify');p.add_argument('--hash',action='store_true')
    p=subs.add_parser('prepare-lfs');p.add_argument('--threshold',type=int,default=DEFAULT_THRESHOLD);p.add_argument('--part-bytes',type=int,default=DEFAULT_PART_BYTES);p.add_argument('--workers',type=int,default=4)
    subs.add_parser('restore')
    subs.add_parser('check-transport')
    p=subs.add_parser('compact-lfs');p.add_argument('--apply',action='store_true');p.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=args.root.resolve()
    if args.command=='verify':verify(root,args.hash)
    elif args.command=='prepare-lfs':prepare_lfs(root,args.threshold,args.part_bytes,args.workers)
    elif args.command=='restore':restore(root)
    elif args.command=='check-transport':
        if check_transport(root)['status']!='ready':raise SystemExit(1)
    else:compact_lfs(root,args.apply,args.workers)


if __name__=='__main__':main()
