"""Completion counterfactuals: check images and memory against actual recorded scenes."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.request import Request,urlopen
from task_contract import TaskPlan


def views(episode):
    images, hashes = {}, {}
    names=['external_north','external_south']
    if list(episode.glob('vlm_plan_completion_*_destination_north.jpg')):
        names += ['destination_north','destination_south']
    for name in names:
        paths=sorted(episode.glob(f'vlm_plan_completion_*_{name}.jpg'))
        if not paths:raise FileNotFoundError(f'no recorded completion view: {episode}/{name}')
        data=paths[-1].read_bytes()
        images[name]=base64.b64encode(data).decode()
        hashes[name]=hashlib.sha256(data).hexdigest()
    return images,hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zero_episode',type=Path,required=True)
    parser.add_argument('--one_each_episode',type=Path,required=True)
    parser.add_argument('--endpoint',default='http://127.0.0.1:8092')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cases=[('zero_complete',args.zero_episode,5,5,[0,0,1,1],'press_button'),
           ('one_each_complete',args.one_each_episode,4,4,[0,0,1,1],'press_button'),
           ('empty_destinations_contradict_done',args.zero_episode,4,4,[0,0,1,1],'wait'),
           ('insufficient_transfers_contradict_done',args.one_each_episode,3,3,[0,0,1,1],'wait'),
           ('still_busy',args.one_each_episode,4,4,[1,0,1,1],'wait'),
           ('peer_not_done',args.one_each_episode,4,4,[0,0,1,0],'wait')]
    results=[]
    for name,episode,red,blue,memory,expected in cases:
        images,hashes=views(episode)
        payload={'event':'plan_completion','images':images,'plan':TaskPlan(red,blue,'north').to_dict(),'memory':memory}
        record={'name':name,'episode':str(episode),'image_sha256':hashes,'plan':payload['plan'],
                'memory':memory,'expected':expected}
        try:
            request=Request(args.endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urlopen(request,timeout=180) as response:actual=json.load(response)
            record.update(actual=actual,passed=actual=={'decision':expected,'button_agent':'north','other_agent_action':'hold'})
        except Exception as exc:record.update(passed=False,error=str(exc))
        results.append(record)
        args.output.write_text(json.dumps({'passed':sum(r['passed'] for r in results),'total':len(cases),'results':results},indent=2))
        print(json.dumps(record),flush=True)
    return 0 if all(r['passed'] for r in results) else 1


if __name__=='__main__':raise SystemExit(main())
