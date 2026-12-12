#!/usr/bin/env python3
"""Inspect local ad images/videos with a quantized Qwen2.5-VL model.

Designed for a Kaggle T4 x2 notebook: two independent workers each load one
4-bit model replica on one GPU and inspect disjoint media assets. Results are
cached by SHA-256 so reruns do not repeat inference for unchanged files.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, multiprocessing as mp, os, re, sqlite3, tempfile, traceback
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'dataset'
DEFAULT_CACHE=ROOT/'evaluation'/'visual_evidence.json'
DEFAULT_USAGE=ROOT/'evaluation'/'vision_usage.json'
DEFAULT_MODEL='Qwen/Qwen2.5-VL-7B-Instruct'
VIDEO_EXTS={'.mp4','.mov','.mkv','.webm','.avi'}


def file_sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def asset_list(data: Path):
    con=sqlite3.connect(data/'ads.sqlite')
    paths=[r[0] for r in con.execute("select distinct media_path from ads where media_path!='' order by media_path")]
    con.close(); assets=[]
    for rel in paths:
        p=data/rel
        if p.is_file():assets.append({'media_path':rel,'absolute_path':str(p),'sha256':file_sha(p),'suffix':p.suffix.lower()})
    return assets


def sample_video(path: Path, max_frames=6):
    """Decode a few evenly spaced frames; return temporary JPEGs with source timestamps."""
    try: import cv2
    except ImportError as e: raise RuntimeError('Video sampling requires opencv-python-headless.') from e
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise RuntimeError(f'Could not open video: {path.name}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 0.0; count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration=count/fps if fps>0 else 0.0
    if count<=0:cap.release();raise RuntimeError(f'No decodable frames in {path.name}')
    n=min(max_frames,count)
    if n==1:indices=[0]
    else:indices=sorted(set(round(i*(count-1)/(n-1)) for i in range(n)))
    frames=[]; temp=tempfile.TemporaryDirectory(prefix='ko-vlm-')
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES,idx); ok,frame=cap.read()
        if not ok:continue
        timestamp=idx/fps if fps>0 else 0.0
        jpg=Path(temp.name)/f'frame_{idx:08d}.jpg'
        cv2.imwrite(str(jpg),frame,[int(cv2.IMWRITE_JPEG_QUALITY),90])
        frames.append({'path':str(jpg),'timestamp_seconds':round(timestamp,3),'timestamp':format_ts(timestamp)})
    cap.release()
    return frames,temp


def format_ts(seconds):
    s=max(0.0,float(seconds)); mm=int(s//60); ss=s-mm*60
    return f'{mm:02d}:{ss:05.2f}'


def build_messages(asset, max_frames):
    p=Path(asset['absolute_path']); ext=asset['suffix']; content=[]; temp=None
    if ext in VIDEO_EXTS:
        frames,temp=sample_video(p,max_frames=max_frames)
        for fr in frames:
            content.append({'type':'text','text':f'Video frame at original timestamp {fr["timestamp"]}.'})
            content.append({'type':'image','image':fr['path']})
        kind='video'; frame_refs=[{'timestamp':x['timestamp'],'timestamp_seconds':x['timestamp_seconds']} for x in frames]
    else:
        content.append({'type':'image','image':str(p)})
        kind='image'; frame_refs=[]
    prompt=(
      'Inspect this marketing creative as visual evidence only. Return exactly one JSON object with keys: '
      'visual_summary (one concise factual sentence), scene_elements (short list of directly visible objects/actions/layout), '
      'visible_text (list of objects with exact_text, confidence [high|medium|low], location, timestamp_or_null), '
      'brand_or_product_cues (short list of directly visible cues), uncertainty (short list). '
      'Transcribe only readable text; do not guess unclear words, addresses, or brands. For video, cite the supplied original frame timestamps; '
      'do not claim to have inspected unsampled portions. Do not infer ad performance, audience response, or conversion lift. '
      'If unsure, say so and lower confidence. No Markdown fences.'
    )
    content.append({'type':'text','text':prompt})
    messages=[{'role':'user','content':content}]
    return messages,kind,frame_refs,temp


def parse_json_answer(text):
    match=re.search(r'\{.*\}',text,re.S)
    if not match:return {'visual_summary':'','scene_elements':[],'visible_text':[],'brand_or_product_cues':[],'uncertainty':['Model response was not valid JSON.'],'raw_response':text[:3000]}
    try:
        x=json.loads(match.group(0))
        if not isinstance(x,dict):raise ValueError('Expected an object')
    except Exception:
        return {'visual_summary':'','scene_elements':[],'visible_text':[],'brand_or_product_cues':[],'uncertainty':['Model response could not be parsed as JSON.'],'raw_response':text[:3000]}
    for key in ('scene_elements','brand_or_product_cues','uncertainty'):
        value=x.get(key,[])
        if not isinstance(value,list):value=[value] if value else []
        x[key]=[str(v).strip() for v in value if str(v).strip()][:30]
    raw_text=x.get('visible_text',[])
    if not isinstance(raw_text,list):raw_text=[raw_text] if raw_text else []
    visible=[]
    for item in raw_text[:40]:
        if isinstance(item,str):
            exact=item.strip(); conf='low'; location='unspecified'; timestamp=None
        elif isinstance(item,dict):
            exact=str(item.get('exact_text') or item.get('text') or item.get('transcription') or '').strip()
            raw_conf=item.get('confidence','low')
            if isinstance(raw_conf,(int,float)):
                conf='high' if raw_conf>=0.8 else ('medium' if raw_conf>=0.5 else 'low')
            else:
                c=str(raw_conf).lower()
                conf='high' if 'high' in c else ('medium' if 'medium' in c or 'moderate' in c else 'low')
            location=str(item.get('location') or item.get('approx_location') or 'unspecified')
            timestamp=item.get('timestamp_or_null',item.get('timestamp'))
            if timestamp in ('','null','None'):timestamp=None
            elif timestamp is not None:timestamp=str(timestamp)
        else:continue
        if exact:visible.append({'exact_text':exact,'confidence':conf,'location':location,'timestamp_or_null':timestamp})
    x['visible_text']=visible
    x['visual_summary']=str(x.get('visual_summary') or x.get('summary') or '').strip()
    return x


def worker(gpu_id, model_id, assets, max_frames, out_path, max_new_tokens):
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    torch.cuda.set_device(gpu_id)
    print(f'[VLM] worker {gpu_id} sees {torch.cuda.get_device_name(gpu_id)}; CUDA available={torch.cuda.is_available()}',flush=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    processor=AutoProcessor.from_pretrained(model_id,min_pixels=256*28*28,max_pixels=768*28*28)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,torch_dtype=torch.float16,quantization_config=quant,device_map={'':gpu_id},low_cpu_mem_usage=True
    ).eval()
    if getattr(model,'generation_config',None) is not None:
        model.generation_config.temperature=None
    print(f'[VLM] worker {gpu_id} model device map: {getattr(model,"hf_device_map",{})}',flush=True)
    records=[]; input_tokens=0; output_tokens=0; calls=0
    for asset in assets:
        temp=None
        try:
            messages,kind,frame_refs,temp=build_messages(asset,max_frames)
            prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            image_inputs,video_inputs=process_vision_info(messages)
            inputs=processor(text=[prompt],images=image_inputs,videos=video_inputs,padding=True,return_tensors='pt')
            inputs={k:v.to(f'cuda:{gpu_id}') if hasattr(v,'to') else v for k,v in inputs.items()}
            in_count=int(inputs['input_ids'].shape[-1]); input_tokens+=in_count
            with torch.inference_mode():
                generated=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True)
            new_tokens=generated[:,inputs['input_ids'].shape[-1]:]
            out_count=int(new_tokens.shape[-1]); output_tokens+=out_count; calls+=1
            decoded=processor.batch_decode(new_tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            parsed=parse_json_answer(decoded)
            records.append({'media_path':asset['media_path'],'sha256':asset['sha256'],'kind':kind,'model':model_id,
                'status':'ok','gpu_id':gpu_id,'frame_refs':frame_refs,'visual':parsed,
                'input_tokens':in_count,'output_tokens':out_count})
            del inputs,generated,new_tokens
        except Exception as e:
            records.append({'media_path':asset['media_path'],'sha256':asset['sha256'],'kind':'video' if asset['suffix'] in VIDEO_EXTS else 'image',
                'model':model_id,'status':'error','gpu_id':gpu_id,'frame_refs':[],'visual':{'visual_summary':'','scene_elements':[],'visible_text':[],'brand_or_product_cues':[],'uncertainty':[str(e)]},
                'input_tokens':0,'output_tokens':0,'error':str(e),'traceback':traceback.format_exc(limit=2)})
        finally:
            if temp is not None:temp.cleanup()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    Path(out_path).write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in records)+'\n',encoding='utf-8')
    usage={'gpu_id':gpu_id,'model':model_id,'calls':calls,'input_tokens':input_tokens,'output_tokens':output_tokens,
           'errors':sum(x['status']!='ok' for x in records)}
    Path(out_path+'.usage.json').write_text(json.dumps(usage,indent=2),encoding='utf-8')


def run(model_id=DEFAULT_MODEL, cache_path=DEFAULT_CACHE, usage_path=DEFAULT_USAGE, workers=2, max_frames=6, max_new_tokens=256, data=DATA):
    cache_path=Path(cache_path); usage_path=Path(usage_path); cache_path.parent.mkdir(parents=True,exist_ok=True); usage_path.parent.mkdir(parents=True,exist_ok=True)
    assets=asset_list(Path(data)); old={}
    if cache_path.exists():
        try:
            loaded=json.loads(cache_path.read_text(encoding='utf-8'))
            old={x['media_path']:x for x in loaded.get('assets',[]) if x.get('status')=='ok'}
            # Normalize caches created by earlier versions too, so a rerun after
            # updating code does not require re-downloading/re-running the model.
            for record in old.values():
                if isinstance(record.get('visual'),dict):
                    record['visual']=parse_json_answer(json.dumps(record['visual'],ensure_ascii=False))
        except Exception:old={}
    todo=[a for a in assets if a['media_path'] not in old or old[a['media_path']].get('sha256')!=a['sha256'] or old[a['media_path']].get('model')!=model_id]
    if not todo:
        print(f'Visual cache is current: {len(assets)} assets; no new inference calls needed.')
        normalized=[old[a['media_path']] for a in assets if a['media_path'] in old]
        cache_path.write_text(json.dumps({'model':model_id,'assets':normalized},ensure_ascii=False,indent=2),encoding='utf-8')
        _write_usage(usage_path,model_id,normalized,len(assets),0)
        return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU not detected; select Kaggle GPU T4 x2 in Notebook settings.')
    n=min(int(workers),torch.cuda.device_count())
    if n<1:raise RuntimeError('No CUDA devices available.')
    shards=[todo[i::n] for i in range(n)]; tmpdir=cache_path.parent/'vision_shards';tmpdir.mkdir(parents=True,exist_ok=True)
    ctx=mp.get_context('spawn'); procs=[]
    for i,shard in enumerate(shards):
        if not shard:continue
        out=str(tmpdir/f'gpu_{i}.jsonl')
        p=ctx.Process(target=worker,args=(i,model_id,shard,max_frames,out,max_new_tokens));p.start();procs.append((p,out))
    usages=[];fresh=[]
    for p,out in procs:
        p.join()
        if p.exitcode!=0:raise RuntimeError(f'Vision worker failed with exit code {p.exitcode}. See Kaggle output above.')
        if Path(out).exists():fresh.extend(json.loads(x) for x in Path(out).read_text(encoding='utf-8').splitlines() if x.strip())
        u=Path(out+'.usage.json')
        if u.exists():usages.append(json.loads(u.read_text(encoding='utf-8')))
    records={**old,**{x['media_path']:x for x in fresh}}
    payload={'model':model_id,'assets':[records[a['media_path']] for a in assets if a['media_path'] in records]}
    cache_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    _write_usage(usage_path,model_id,payload['assets'],len(assets),len(todo))
    for p in tmpdir.glob('*'):p.unlink(missing_ok=True)
    tmpdir.rmdir()
    print(f'Vision inspection finished: {len(fresh)} model calls over {len(todo)} uncached assets; cache at {cache_path}')


def _write_usage(path,model,assets,total_assets,processed):
    path.parent.mkdir(parents=True,exist_ok=True)
    successes=[x for x in assets if x.get('status')=='ok' and int(x.get('input_tokens',0))>0]
    input_tokens=sum(int(x.get('input_tokens',0)) for x in successes)
    output_tokens=sum(int(x.get('output_tokens',0)) for x in successes)
    errors=sum(x.get('status')!='ok' for x in assets)
    try:
        with (DATA/'marketing_requests.csv').open(encoding='utf-8-sig',newline='') as f:request_count=sum(1 for _ in csv.DictReader(f))
    except Exception:request_count=0
    gpu_ids=sorted({x.get('gpu_id') for x in assets if x.get('gpu_id') is not None})
    obj={'provider':'Hugging Face model weights, local Transformers inference','model':model,'assets_in_manifest':total_assets,
      'uncached_assets_processed':processed,'cache_hits':max(0,total_assets-processed),'calls':len(successes),
      'input_tokens':input_tokens,'output_tokens':output_tokens,'total_tokens':input_tokens+output_tokens,
      'requests_in_output_run':request_count,'average_total_tokens_per_request':round((input_tokens+output_tokens)/request_count,2) if request_count else None,
      'errors':errors,'hosted_api_cost_usd':0.0,'gpu_ids_used':gpu_ids}
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    report=path.parent/'usage_report.md'
    report.write_text(f'''# Token usage and cost report\n\nFull media-analysis evidence used for the output run: {request_count} requests, {total_assets} unique local creative assets, {len(successes)} visual-analysis calls represented in the final cache.\n\n| Provider / model | Calls | Input tokens | Output tokens | Total tokens | Estimated cost |\n|---|---:|---:|---:|---:|---:|\n| Local Transformers inference / `{model}` | {len(successes)} | {input_tokens} | {output_tokens} | {input_tokens+output_tokens} | $0.00 hosted API cost |\n| **Total** | **{len(successes)}** | **{input_tokens}** | **{output_tokens}** | **{input_tokens+output_tokens}** | **$0.00 hosted API cost** |\n\n- Requests in output run: **{request_count}**\n- Average model tokens per request: **{obj['average_total_tokens_per_request'] if obj['average_total_tokens_per_request'] is not None else 'n/a'}**\n- New uncached assets processed this invocation: {processed}; reused cache entries: {obj['cache_hits']}.\n- GPU IDs used for cached inferences: {gpu_ids}.\n- Failed assets: {errors}.\n- Hosted model calls: 0; hosted inference API cost: $0.00.\n- Model weights are downloaded from Hugging Face by `from_pretrained`; Kaggle internet must be enabled for the first run.\n''',encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default=DEFAULT_MODEL);ap.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    ap.add_argument('--usage',type=Path,default=DEFAULT_USAGE);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--max-frames',type=int,default=6);ap.add_argument('--max-new-tokens',type=int,default=256)
    ap.add_argument('--data',type=Path,default=DATA)
    a=ap.parse_args();run(a.model,a.cache,a.usage,a.workers,a.max_frames,a.max_new_tokens,a.data)
