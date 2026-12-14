import argparse
import json
from pathlib import Path

from .data import RATE,read_audio
from .listener import listen,load


def classify(model, signal, sa=None, adaptive=False):
    labels=model["config"]["labels"]
    durations = [30,90,180] if adaptive else [180]
    history=[]
    for seconds in durations:
        clip=signal[:seconds*RATE]
        try:
            p,tonic,voiced=listen(model,clip,sa)
        except (ValueError, RuntimeError) as exc:
            if seconds==durations[-1] or len(clip)==len(signal):
                raise
            history.append({"seconds":seconds,"error":str(exc)})
            continue
        top=(-p).argsort()[:3]
        history.append({"seconds":round(len(clip)/RATE,2),"sa_hz":round(tonic,2),
            "voiced_fraction":round(voiced,3),
            "top3":[{"raga":str(labels[j]),"confidence":round(float(p[j]),4)} for j in top]})
        if p.max()>=.90 or len(clip)==len(signal):
            break
    return {"decision":history[-1],"passes":history,"uncertain":bool(p.max()<.90)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("audio",type=Path)
    parser.add_argument("--sa",type=float)
    limit=parser.add_mutually_exclusive_group()
    limit.add_argument("--adaptive",action="store_true")
    limit.add_argument("--seconds",type=int,choices=range(2,181),metavar="2..180")
    args=parser.parse_args()
    signal=read_audio(args.audio,args.seconds or 180)
    print(json.dumps(classify(load(),signal,args.sa,args.adaptive),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

