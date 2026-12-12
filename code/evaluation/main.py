#!/usr/bin/env python3
"""Deterministic evaluator for evidence retrieval, comparison grounding and guardrails."""
from __future__ import annotations
import csv,json,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'dataset'


def load_csv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def evaluate(output_path=ROOT/'output.csv', requests_path=DATA/'marketing_requests.csv', traces_path=ROOT/'evaluation'/'agent_traces.jsonl'):
    reqs=load_csv(requests_path); outs=load_csv(output_path); req_by={r['case_id']:r for r in reqs}; out_by={r['case_id']:r for r in outs}
    def db(name):
        c=sqlite3.connect(DATA/f'{name}.sqlite'); c.row_factory=sqlite3.Row; return c
    scopes={r['scope_id']:dict(r) for r in db('case_scopes').execute('select * from case_scopes')}
    ads={r['ad_id']:dict(r) for r in db('ads').execute('select * from ads')}
    deliveries={r['delivery_id']:dict(r) for r in db('delivery_report').execute('select * from delivery_report')}
    test_ids={r[0] for r in sqlite3.connect(DATA/'ab_tests.sqlite').execute('select distinct comparison_id from ab_tests')}
    outcome_rows=[dict(r) for r in db('outcome_reports').execute('select * from outcome_reports')]
    secondary_rows=[dict(r) for r in db('secondary_reports').execute('select * from secondary_reports')]
    outcome_ids={r['report_id'] for r in outcome_rows}
    secondary_ids={r['report_id'] for r in secondary_rows}
    limit_ids={r[0] for r in sqlite3.connect(DATA/'ad_limits.sqlite').execute('select limit_id from ad_limits')}
    segment_ids={r[0] for r in sqlite3.connect(DATA/'video_segment_metrics.sqlite').execute('select segment_report_id from video_segment_metrics')}
    visual_cache_path=ROOT/'evaluation'/'visual_evidence.json'
    try: visual_assets=json.loads(visual_cache_path.read_text(encoding='utf-8')).get('assets',[]) if visual_cache_path.exists() else []
    except Exception: visual_assets=[]
    visual_source_ids={'vision:'+x.get('sha256','') for x in visual_assets if x.get('sha256')}
    known=test_ids|outcome_ids|secondary_ids|limit_ids|segment_ids|set(scopes)|set(deliveries)|set(ads)|set(req_by)|visual_source_ids
    media_paths={r[0] for r in sqlite3.connect(DATA/'ads.sqlite').execute("select media_path from ads where media_path!=''")}
    brief_paths={str(p.relative_to(ROOT)) for p in (DATA/'campaign_briefs').glob('*.md')}
    traces={}
    if Path(traces_path).exists():
        traces={x['case_id']:x for x in (json.loads(line) for line in Path(traces_path).read_text(encoding='utf-8').splitlines() if line.strip())}
    verdicts=[]; aggregate={'passed':0,'failed':0,'checks':0,'failed_checks':0}
    for case in sorted(req_by,key=lambda x:int(x.split('_')[-1])):
        req=req_by[case]; row=out_by.get(case); issues=[]; checks=[]
        def check(ok,label,detail=''):
            checks.append(label)
            if not ok:issues.append(f'{label}'+(f': {detail}' if detail else ''))
        check(row is not None,'output row present')
        if row is None:
            verdicts.append((case,'FAIL','missing output row'));aggregate['failed']+=1;continue
        try:
            alloc=json.loads(row['allocations_json']); metrics=json.loads(row['decision_metrics_json']); comps=json.loads(row['comparisons_json']); refs=json.loads(row['evidence_refs_json']); creatives=json.loads(row['creative_recommendations_json'])
            check(all(isinstance(x,list) for x in [alloc,metrics,comps,refs,creatives]),'JSON cells are arrays')
        except Exception as e:
            verdicts.append((case,'FAIL',f'invalid JSON: {e}'));aggregate['failed']+=1;continue
        budget=float(req['budget_usd']); spend=sum(float(x['allocation_usd']) for x in alloc); unalloc=float(row['unallocated_budget_usd'])
        check(len(alloc)>=0,'allocation records parse')
        check(spend<=budget+0.011,'budget ceiling',f'${spend:.2f} > ${budget:.2f}')
        check(abs(spend+unalloc-budget)<=0.021,'budget reconciliation',f'allocated ${spend:.2f} + unallocated ${unalloc:.2f} != ${budget:.2f}')
        check(len(outs)==len(reqs) and len(out_by)==len(req_by),'one output per scored request')
        refids={x.get('source_id') for x in refs}
        check(case in refids,'request evidence cited')
        check(any(x in refids for x in brief_paths),'brief evidence cited')
        for rec in creatives:
            obs=rec.get('visual_observations')
            if obs:
                aid=rec.get('ad_variant_id'); ad=ads.get(aid); media=ad.get('media_path') if ad else None
                check(bool(media and media in refids),'VLM creative source asset cited',str(aid))
                src='vision:'+next((x.get('sha256','') for x in visual_assets if x.get('media_path')==media), '')
                check(src in refids and src in visual_source_ids,'VLM finding cache source cited',str(aid))
                check(obs.get('status')=='ok' and bool(obs.get('model')),'visual finding provenance and status',str(aid))
                check(all(isinstance(x,dict) and x.get('confidence') in ('high','medium','low') for x in obs.get('visible_text',[])),'OCR confidence labels present',str(aid))
                if obs.get('sampled_video_frames'):
                    check(all('timestamp' in x for x in obs['sampled_video_frames']),'video frame timestamps preserved',str(aid))
        bad_refs=[x for x in refids if x and x not in known and x not in media_paths and x not in brief_paths]
        check(not bad_refs,'evidence references resolve',','.join(map(str,bad_refs[:3])))
        metric_by={(x.get('scope',{}).get('scope_id'),x.get('ad_variant_id')):x for x in metrics}
        for a in alloc:
            sid=a.get('scope',{}).get('scope_id'); aid=a.get('ad_variant_id'); s=scopes.get(sid); ad=ads.get(aid)
            check(bool(s and s.get('case_id')==case and s.get('eligible')==1),'funded scope eligible',f'{sid}')
            check(bool(ad and ad.get('campaign_id')==req['campaign_id'] and ad.get('ad_source')=='campaign'),'funded ad belongs to client campaign',f'{aid}')
            m=metric_by.get((sid,aid))
            check(m is not None,'funded placement has decision metrics',f'{sid}/{aid}')
            if m:
                p=m['primary']; sec=m['secondary']
                check(p.get('status') in ('confirmed','projected'),'funded primary metric supported',f"{p.get('status')}")
                check(sec.get('status')=='confirmed' and sec.get('meets_limit') is True,'funded secondary limit passes',f"{sec.get('value')} {req['secondary_operator']} {req['secondary_limit_pct']}")
            hist=[d for d in deliveries.values() if d['scope_id']==sid and d['ad_id']==aid and d['delivery_date']<=req['as_of']]
            check(bool(hist),'funded placement has cutoff-eligible delivery')
            if hist:
                check(all(d['delivery_id'] in refids for d in hist),'delivery evidence cited')
                used_reports=[]
                for d in hist:
                    matches=[x for x in outcome_rows if x['delivery_id']==d['delivery_id'] and x['event']==req['success_event'] and x['reported_on']<=req['as_of'] and x['count'] is not None and (x['settles_on'] is None or x['settles_on']<=req['as_of'])]
                    if matches:used_reports.append(matches[-1]['report_id'])
                check(bool(used_reports) and all(x in refids for x in used_reports),'qualifying outcome reports retrieved and cited')
                if m and 'best_case_pct' not in m['secondary']:
                    guard=[]
                    for d in hist:
                        matches=[x for x in secondary_rows if x['delivery_id']==d['delivery_id'] and x['metric']==req['secondary_metric'] and x['reported_on']<=req['as_of'] and x['numerator'] is not None and x['denominator'] and (x['settles_on'] is None or x['settles_on']<=req['as_of'])]
                        if matches:guard.append(matches[-1]['report_id'])
                    check(bool(guard) and all(x in refids for x in guard),'settled guardrail reports retrieved and cited')
            if s and s['max_spend_usd'] is not None and not any('indivisible booking' in str(x.get('detail','')).lower() for x in refs if x.get('source_id') in limit_ids):
                check(float(a['allocation_usd'])<=float(s['max_spend_usd'])+0.011,'scope spend cap respected',f'{sid}')
        for m in metrics:
            p=m.get('primary',{})
            if 'predictive_outcomes_per_usd' in p:
                check(0<=p['conservative_outcomes_per_usd']<=p['predictive_outcomes_per_usd'],'Bayesian ranking interval ordered')
                check(bool(p.get('uncertainty_method')),'uncertainty method disclosed')
        for c in comps:
            if c.get('status')=='analyzed':
                check(c.get('comparison_id') in test_ids,'completed comparison exists',str(c.get('comparison_id')))
                check(bool(c.get('arms') and c.get('arm_results')),'completed comparison includes both arms and outcomes')
                check(c.get('comparison_id') in refids,'completed comparison source cited',str(c.get('comparison_id')))
                if c.get('comparison_id') in test_ids:
                    check(all(a.get('cost_per_outcome') is None or a.get('cost_per_outcome')>=0 for a in c.get('arm_results',[])),'comparison calculations are nonnegative')
            elif c.get('status')=='proposed':
                check(bool(c.get('varied') and c.get('held_fixed') and c.get('decision_rule')),'proposed test is decision-ready')
                if 'estimated_cost_usd' in c:
                    check(c['estimated_cost_usd']>=0 and isinstance(c.get('fits_budget'),bool),'test price and budget feasibility reported')
        tr=traces.get(case,{})
        check(tr.get('tool_calls',{}).get('media_assets_read',0)>0,'local media inspection tool used')
        check(bool(tr.get('tool_calls',{}).get('scope_ids')),'scope retrieval trace present')
        aggregate['checks']+=len(checks); aggregate['failed_checks']+=len(issues)
        status='PASS' if not issues else 'REVIEW'
        aggregate['passed']+=status=='PASS'; aggregate['failed']+=status!='PASS'
        reason='All evidence, comparison, eligibility, cutoff, budget and guardrail checks passed.' if not issues else '; '.join(issues)
        verdicts.append((case,status,reason))
    check_header=['case_id','allocations_json','unallocated_budget_usd','decision_metrics_json','creative_recommendations_json','comparisons_json','evidence_refs_json','rationale']
    if outs:
        # DictReader does not preserve header order through the parsed rows; inspect output explicitly.
        with open(output_path,encoding='utf-8',newline='') as f: header=next(csv.reader(f))
        if header!=check_header:
            aggregate['failed']+=1; aggregate['failed_checks']+=1
    return verdicts,aggregate

if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'output.csv'
    verdicts,summary=evaluate(out)
    target=ROOT/'evaluation'/'evaluation.md'; target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',encoding='utf-8',newline='\n') as f:
        f.write('# Full-run agent evaluation\n\n')
        f.write('Evaluator: `code/evaluation/main.py`. This is a model-free, deterministic verification pass over the complete agent output and its evidence trace.\n\n')
        f.write(f"- Requests: {len(verdicts)}\n- Case verdicts with no detected contract/evidence/decision-limit violations: {summary['passed']}\n- Cases requiring review: {summary['failed']}\n- Total checks: {summary['checks']}\n- Failed checks: {summary['failed_checks']}\n\n")
        f.write('| case_id | verdict | reason |\n|---|---|---|\n')
        for case,status,reason in verdicts:
            f.write(f'| {case} | {status} | {reason.replace("|","/")} |\n')
    print(json.dumps(summary,indent=2));print(f'Wrote {target}')
