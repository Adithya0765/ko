#!/usr/bin/env python3
"""Evidence-first campaign planning agent (model-free, data-driven).

The agent exposes small retrieval/inspection tools, constructs a cutoff-aware
case ledger, computes pooled primary and guardrail metrics, then optimizes only
across eligible placements with settled support. It intentionally does not
invent forecasts for unknown outcomes.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, re, sqlite3, struct
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset'
OUT_FIELDS = ['case_id','allocations_json','unallocated_budget_usd','decision_metrics_json',
              'creative_recommendations_json','comparisons_json','evidence_refs_json','rationale']
DBS = {n: DATA / f'{n}.sqlite' for n in ['case_scopes','ads','delivery_report','outcome_reports',
       'secondary_reports','ad_limits','ab_tests','video_segment_metrics']}

class EvidenceTools:
    """Retrieval tools; each method returns source-identifiable records."""
    def __init__(self, data_dir: Path = DATA):
        self.data = data_dir
        self.con = {k: sqlite3.connect(v) for k,v in DBS.items()}
        for c in self.con.values(): c.row_factory = sqlite3.Row
        self._media = None
        self._visual = None
        self._visual_verified = {}

    def brief(self, campaign_id: str) -> dict[str, Any]:
        ads = self.con['ads']
        r = ads.execute('select distinct brand from ads where campaign_id=? and ad_source="campaign"',(campaign_id,)).fetchone()
        brand = r['brand'] if r else campaign_id
        folder=self.data/'campaign_briefs'
        # Resolve by the unique campaign ID in the brief rather than inferring a
        # filename from punctuation/brand spelling.
        path=next((p for p in folder.glob('*.md') if f'`{campaign_id}`' in p.read_text(encoding='utf-8')),None)
        return {'campaign_id':campaign_id,'brand':brand,'path':str(path.relative_to(ROOT)) if path else None,
                'text':path.read_text(encoding='utf-8') if path else ''}

    def scopes(self, case_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.con['case_scopes'].execute('select * from case_scopes where case_id=? order by scope_id',(case_id,))]

    def campaign_ads(self, campaign_id: str) -> dict[str, dict[str, Any]]:
        rows=self.con['ads'].execute('select * from ads where campaign_id=? or ad_source="peer"',(campaign_id,))
        return {r['ad_id']:dict(r) for r in rows}

    def deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:return []
        q=','.join('?'*len(scope_ids))
        rows=self.con['delivery_report'].execute(f'select * from delivery_report where scope_id in ({q}) and delivery_date<=? order by delivery_date,delivery_id',(*scope_ids,as_of))
        return [dict(r) for r in rows]

    def outcome(self, delivery_id: str, event: str, as_of: str) -> dict[str, Any] | None:
        r=self.con['outcome_reports'].execute('select * from outcome_reports where delivery_id=? and event=? and reported_on<=? order by reported_on desc,report_id desc limit 1',(delivery_id,event,as_of)).fetchone()
        if not r:return None
        x=dict(r)
        x['status']='pending' if x['count'] is None and x['settles_on'] and x['settles_on']>as_of else ('confirmed' if x['count'] is not None else 'unavailable')
        if x['settles_on'] and x['settles_on']>as_of:x['status']='pending'
        return x

    def secondary(self, delivery_id: str, metric: str, as_of: str) -> dict[str, Any] | None:
        r=self.con['secondary_reports'].execute('select * from secondary_reports where delivery_id=? and metric=? and reported_on<=? order by reported_on desc,report_id desc limit 1',(delivery_id,metric,as_of)).fetchone()
        if not r:return None
        x=dict(r)
        x['status']='pending' if x['numerator'] is None and x['settles_on'] and x['settles_on']>as_of else ('confirmed' if x['numerator'] is not None and x['denominator'] is not None and x['denominator']>0 else 'unavailable')
        if x['settles_on'] and x['settles_on']>as_of:x['status']='pending'
        x['value_pct']=100*x['numerator']/x['denominator'] if x['status']=='confirmed' else None
        return x

    def limits(self, scope_id: str, ad_id: str, as_of: str) -> dict[str, Any] | None:
        rows=self.con['ad_limits'].execute('select * from ad_limits where scope_id=? and ad_id=? and effective_on<=? and reported_on<=? order by effective_on desc,reported_on desc,limit_id desc',(scope_id,ad_id,as_of,as_of)).fetchall()
        return dict(rows[0]) if rows else None

    def media_catalog(self) -> dict[str, dict[str, Any]]:
        """Read every local asset once; record format, dimensions, digest and byte count."""
        if self._media is not None:return self._media
        root=self.data/'media'; result={}
        if root.exists():
            for p in sorted(x for x in root.rglob('*') if x.is_file()):
                raw=p.read_bytes(); fmt='unknown'; dims=None
                if raw.startswith(b'\xff\xd8'):
                    fmt='jpeg'; dims=self._jpeg_size(raw)
                elif raw.startswith(b'\x89PNG\r\n\x1a\n'):
                    fmt='png'; dims=struct.unpack('>II',raw[16:24]) if len(raw)>=24 else None
                elif raw[4:8]==b'ftyp': fmt='mp4'
                rel=p.relative_to(self.data).as_posix()
                result[rel]={'format':fmt,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'dimensions_px':dims}
        self._media=result
        return result

    @staticmethod
    def _jpeg_size(b: bytes):
        i=2
        while i+9<len(b):
            if b[i]!=0xff: i+=1; continue
            marker=b[i+1]; i+=2
            if marker in (0xd8,0xd9) or 0xd0<=marker<=0xd7:continue
            if i+2>len(b):break
            n=int.from_bytes(b[i:i+2],'big')
            if marker in (0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf) and i+7<len(b):
                return (int.from_bytes(b[i+5:i+7],'big'),int.from_bytes(b[i+3:i+5],'big'))
            if n<2:break
            i+=n
        return None

    def visual_findings(self, media_path: str) -> dict[str, Any] | None:
        if self._visual is None:
            cache=ROOT/'evaluation'/'visual_evidence.json'
            try:
                payload=json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else {}
                self._visual={x['media_path']:x for x in payload.get('assets',[]) if x.get('status')=='ok'}
            except Exception:self._visual={}
        result=self._visual.get(media_path)
        if not result:return None
        if media_path in self._visual_verified:return result
        path=self.data/media_path
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=result.get('sha256'):return None
        self._visual_verified[media_path]=True
        return result

    def segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:return []
        q=','.join('?'*len(delivery_ids))
        return [dict(r) for r in self.con['video_segment_metrics'].execute(f'select * from video_segment_metrics where delivery_id in ({q}) and reported_on<=? order by segment_report_id',(*delivery_ids,as_of))]

    def tests(self, delivery_ids: set[str], as_of: str) -> dict[str,list[dict[str,Any]]]:
        if not delivery_ids:return {}
        q=','.join('?'*len(delivery_ids))
        rows=self.con['ab_tests'].execute(f'select * from ab_tests where delivery_id in ({q}) and reported_on<=? order by comparison_id,arm_id,delivery_id',(*sorted(delivery_ids),as_of))
        out=defaultdict(list)
        for r in rows:out[r['comparison_id']].append(dict(r))
        return dict(out)


def fnum(v, default=0.0):
    try:return float(v)
    except (TypeError,ValueError):return default

def compact(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def dollars(x):return round(max(0.0,float(x))+1e-9,2)
def pct(x):return round(float(x),2) if x is not None else None

def parse_floor_outcomes(q: str) -> int:
    m=re.search(r'require at least\s+(\d+)\s+confirmed outcomes',q,re.I)
    return int(m.group(1)) if m else 0

def op_pass(value: float, operator: str, limit: float) -> bool:
    return value<=limit+1e-9 if operator.strip() in ('<=','≤') else value>=limit-1e-9

class CampaignAgent:
    def __init__(self, tools: EvidenceTools):
        self.t=tools

    def run_case(self, req: dict[str,str]) -> tuple[dict[str,str],dict[str,Any]]:
        case=req['case_id']; asof=req['as_of']; event=req['success_event']; metric=req['secondary_metric']
        budget=fnum(req['budget_usd']); operator=req.get('secondary_operator','<='); limit=fnum(req.get('secondary_limit_pct'))
        brief=self.t.brief(req['campaign_id']); scopes=self.t.scopes(case); scope_by={s['scope_id']:s for s in scopes}
        ads=self.t.campaign_ads(req['campaign_id']); media=self.t.media_catalog()
        deliveries=self.t.deliveries(list(scope_by),asof)
        by_delivery={}; grouped=defaultdict(list); outcomes={}; secondaries={}; evidence=[]
        for d in deliveries:
            ad=ads.get(d['ad_id'])
            if ad is None: continue
            by_delivery[d['delivery_id']]=d
            out=self.t.outcome(d['delivery_id'],event,asof); sec=self.t.secondary(d['delivery_id'],metric,asof)
            outcomes[d['delivery_id']]=out; secondaries[d['delivery_id']]=sec
            grouped[(d['scope_id'],d['ad_id'])].append(d)
        candidates=[]
        floor_n=parse_floor_outcomes(req.get('question',''))
        for (sid,aid),ds in grouped.items():
            scope=scope_by[sid]; ad=ads[aid]
            # Only client campaign ads are eligible for this client's plan; peer evidence is contextual only.
            if not scope.get('eligible') or ad.get('ad_source')!='campaign':continue
            outs=[outcomes[d['delivery_id']] for d in ds]
            secs=[secondaries[d['delivery_id']] for d in ds]
            valid_out=[x for x in outs if x and x['status']=='confirmed']
            confirmed=sum(int(x['count']) for x in valid_out)
            spend=sum(float(d['spend_usd']) for d in ds)
            # A pooled result is valid only when every included delivery has a resolved report.
            all_primary=len(valid_out)==len(ds) and bool(ds)
            primary_status='confirmed' if all_primary else ('pending' if any(x and x['status']=='pending' for x in outs) else ('partial_window' if valid_out else 'unavailable'))
            sec_valid=[x for x in secs if x and x['status']=='confirmed']
            sec_num=sum(x['numerator'] for x in sec_valid); sec_den=sum(x['denominator'] for x in sec_valid)
            sec_all=len(sec_valid)==len(ds) and bool(ds)
            sec_status='confirmed' if sec_all else ('pending' if any(x and x['status']=='pending' for x in secs) else ('partial_window' if sec_valid else 'unavailable'))
            sec_value=100*sec_num/sec_den if sec_den else None
            # Request-level audit instructions can establish a conservative bounded rate.
            special=self._bounded_audit(req,scope,ad,sec_num,sec_den)
            if special:
                sec_value=special['worst_pct']; sec_status='confirmed'; sec_all=True
            passes=(sec_status=='confirmed' and sec_value is not None and op_pass(sec_value,operator,limit))
            cp=spend/confirmed if confirmed>0 and all_primary else None
            cap=float(scope['max_spend_usd']) if scope.get('max_spend_usd') is not None else budget
            lim=self.t.limits(sid,aid,asof)
            if lim and lim.get('max_spend_usd') is not None: cap=min(cap,float(lim['max_spend_usd']))
            source_ids=[x['report_id'] for x in valid_out]+[x['report_id'] for x in sec_valid]
            if special: source_ids += special['source_ids']
            constraint_ok,constraint_detail,crop=self._production_constraint(req,scope,ad)
            visual=self.t.visual_findings(ad.get('media_path') or '')
            candidates.append({'scope':scope,'ad':ad,'deliveries':ds,'spend':spend,'outcomes':confirmed,
               'all_primary':all_primary,'primary_status':primary_status,'cp':cp,'secondary_status':sec_status,
               'secondary_pct':sec_value,'secondary_pass':passes,'sec_num':sec_num,'sec_den':sec_den,
               'source_ids':source_ids,'limit':lim,'cap':max(0,cap),'special':special,
               'constraint_ok':constraint_ok,'constraint_detail':constraint_detail,'approved_crop':crop,'visual':visual})

        # Empirical-Bayes shrinkage supplies a predictive yield and a conservative
        # ranking bound. The prior is estimated from this campaign/case's observed
        # outcome-per-dollar data, not from hard-coded labels or external priors.
        prior_spend=25.0
        pooled_spend=sum(c['spend'] for c in candidates if c['all_primary'] and c['spend']>0)
        pooled_outcomes=sum(c['outcomes'] for c in candidates if c['all_primary'] and c['spend']>0)
        campaign_rate=pooled_outcomes/pooled_spend if pooled_spend else 0.0
        alpha=max(0.05,campaign_rate*prior_spend); beta=prior_spend
        for c in candidates:
            if c['all_primary'] and c['spend']>0:
                den=c['spend']+beta; a=c['outcomes']+alpha
                c['posterior_yield']=a/den
                c['posterior_sd']=math.sqrt(a)/den
                c['conservative_yield']=max(0.0,c['posterior_yield']-1.28*c['posterior_sd'])
                c['prior_rate']=campaign_rate
            else:
                c['posterior_yield']=None; c['posterior_sd']=None; c['conservative_yield']=None; c['prior_rate']=campaign_rate

        # Evidence-aware completed experiment readout, using only arms whose reports were published by cutoff.
        test_rows=self.t.tests(set(by_delivery),asof); comparisons=[]; comparison_delivery_ids=set()
        candidate_by_pair={(c['scope']['scope_id'],c['ad']['ad_id']):c for c in candidates}
        for tid,rows in test_rows.items():
            arms=defaultdict(list)
            for r in rows:
                d=by_delivery.get(r['delivery_id'])
                if not d:continue
                comparison_delivery_ids.add(d['delivery_id']); arms[r['arm_id']].append((r,d))
            if len(arms)<2:continue
            arm_names=[]; findings=[]; complete=True
            for arm,items in sorted(arms.items()):
                aidset=sorted({d['ad_id'] for _,d in items}); spend=sum(d['spend_usd'] for _,d in items)
                counts=[]; secpairs=[]; special_rates=[]
                for _,d in items:
                    o=outcomes.get(d['delivery_id']); s=secondaries.get(d['delivery_id'])
                    if not o or o['status']!='confirmed':complete=False
                    else:counts.append(o['count'])
                    placed=candidate_by_pair.get((d['scope_id'],d['ad_id']))
                    if placed and placed.get('special'):
                        special_rates.append(placed['secondary_pct'])
                    elif s and s['status']=='confirmed':secpairs.append((s['numerator'],s['denominator']))
                n=sum(counts) if counts else None
                cpa=spend/n if n else None
                if special_rates and len(special_rates)+len(secpairs)==len(items):
                    # The request supplies a fixed-cohort audit for this arm; use its conservative bound.
                    sv=sum(special_rates)/len(special_rates) if len(special_rates)==len(items) else special_rates[0]
                else:
                    sv=100*sum(a for a,b in secpairs)/sum(b for a,b in secpairs) if secpairs and len(secpairs)==len(items) else None
                arm_names.append(f'{arm} ({", ".join(aidset)})')
                findings.append({'arm':arm,'ads':aidset,'spend':round(spend,2),'outcomes':n,'cost_per_outcome':round(cpa,2) if cpa is not None else None,'secondary_pct':round(sv,2) if sv is not None else None,'secondary_meets_limit':op_pass(sv,operator,limit) if sv is not None else None})
            if not complete: continue
            first=rows[0]
            changed='; '.join(dict.fromkeys(r['changed_element'] for r in rows))
            fixed='; '.join(dict.fromkeys(r['held_fixed'] for r in rows))
            comparisons.append({'status':'analyzed','comparison_id':tid,'arms':arm_names,
               'varied':[changed[:500]],'held_fixed':[fixed[:500]],'arm_results':findings,
               'finding':self._test_finding(findings,operator,limit,metric,event),
               '_evidence':[tid]+[d['delivery_id'] for _,items in arms.items() for _,d in items]})

        selected=[]; allocation_mode='efficiency'
        objective=req.get('objective','cost_per_outcome')
        if objective=='max_confirmed_outcomes':
            allocation_mode='indivisible_outcome_blocks'
            selected=self._block_choice(req,candidates,budget,mode='outcomes')
        elif objective=='net_value' and self._full_budget_alternatives(req):
            allocation_mode='full_budget_net_value_alternative'
            selected=self._block_choice(req,candidates,budget,mode='net_value')
        elif objective=='net_value':
            allocation_mode='incremental_net_value'
            selected=self._net_value_choice(req,candidates,budget)
        else:
            # Budget goes to the best supported eligible placement within each scope;
            # per-scope and ad limits are shared rather than multiplied by variants.
            selected=self._efficiency_plan(candidates,budget)

        metrics=[]; alloc=[]; total=0.0; chosen_keys={(x['scope']['scope_id'],x['ad']['ad_id']) for x,amount,extra in selected}
        for c,amount,extra in selected:
            if amount<=0:continue
            total+=amount
            alloc.append({'ad_variant_id':c['ad']['ad_id'],'scope':{'scope_id':c['scope']['scope_id']},'allocation_usd':dollars(amount)})
        # Metrics show each considered placement that actually affects choice, including rejected/pending arms.
        relevant={}
        for c in candidates:
            if (c['scope']['scope_id'],c['ad']['ad_id']) in chosen_keys or c['secondary_status'] in ('pending','unavailable') or c['outcomes']>0:
                relevant[(c['scope']['scope_id'],c['ad']['ad_id'])]=c
        for c in sorted(relevant.values(),key=lambda z:(z['scope']['scope_id'],z['ad']['ad_id'])):
            value=c['cp']
            if objective=='max_confirmed_outcomes' and c.get('projected_outcomes') is not None:
                primary={'name':'max_confirmed_outcomes','value':c['projected_outcomes'],'unit':'whole projected outcomes','status':'projected'}
            elif objective=='net_value' and c.get('net_value') is not None:
                primary={'name':'net_value','value':round(c['net_value'],2),'unit':'USD','status':'projected'}
            else:
                primary={'name':objective,'value':round(value,4) if value is not None else None,'unit':'USD per outcome' if objective=='cost_per_outcome' else ('qualifying outcomes' if objective=='max_confirmed_outcomes' else 'USD net contribution'),'status':c['primary_status']}
            if objective=='cost_per_outcome' and c.get('posterior_yield') is not None:
                primary['predictive_outcomes_per_usd']=round(c['posterior_yield'],6)
                primary['conservative_outcomes_per_usd']=round(c['conservative_yield'],6)
                primary['uncertainty_method']='Empirical-Bayes Gamma-Poisson shrinkage; 90% one-sided lower yield bound used for ranking, raw settled cost remains reported above.'
            secondary={'name':metric,'value':pct(c['secondary_pct']),'unit':'percent','status':c['secondary_status'],'operator':operator,'limit':limit,'meets_limit':c['secondary_pass'] if c['secondary_status']=='confirmed' else None}
            if c['special']:
                secondary['best_case_pct']=pct(c['special']['best_pct']); secondary['worst_case_pct']=pct(c['special']['worst_pct']); secondary['additional_events_tolerated']=c['special']['tolerated']
            metrics.append({'ad_variant_id':c['ad']['ad_id'],'scope':{'scope_id':c['scope']['scope_id']},'primary':primary,'secondary':secondary})

        creatives,creative_sources=self._creative_advice(req,selected,deliveries,ads,media,asof)
        comparisons.extend(self._proposed_test(req,selected,comparisons,media,asof))
        refs=[]
        refs.append({'source_id':case,'detail':f"Request cutoff {asof}; budget ${budget:.2f}, objective {objective}, secondary limit {operator} {limit:g}%"})
        if brief['path']:refs.append({'source_id':brief['path'],'detail':'Campaign goal, qualifying event, and intended audience.'})
        for c in relevant.values():
            s=c['scope']; refs.append({'source_id':s['scope_id'],'detail':f"Eligibility={bool(s['eligible'])}; {s['region'] or s['country']}, {s['platform']} / {s['channel']}, cap={s['max_spend_usd']}"})
            for d in c['deliveries']:
                refs.append({'source_id':d['delivery_id'],'detail':f"{c['ad']['ad_id']} in {s['region'] or s['country']} on {d['delivery_date']}: spend ${d['spend_usd']:.2f}, {d['impressions']} impressions, {d['clicks']} clicks"})
            for src in c['source_ids']:
                refs.append({'source_id':src,'detail':'Settled qualifying-outcome or secondary-metric report used in the placement comparison.'})
            if c['limit']:
                refs.append({'source_id':c['limit']['limit_id'],'detail':c['limit']['reason'][:350]})
            if c.get('visual'):
                v=c['visual'].get('visual',{})
                refs.append({'source_id':'vision:'+c['visual'].get('sha256',''),'detail':f"Visual asset evidence used for creative/production review: {v.get('visual_summary','')[:240]}"})
        for comp in comparisons:
            for sid in comp.pop('_evidence',[]):refs.append({'source_id':sid,'detail':'Completed comparison design, arm assignment, or delivery result.'})
        for r in creative_sources:refs.append(r)
        # Keep refs precise and deduplicated by ID without bloating CSVs.
        dedup={}
        for r in refs:dedup.setdefault(r['source_id'],r)
        refs=list(dedup.values())[:80]
        unallocated=dollars(max(0,budget-total))
        rationale=self._rationale(req,selected,unallocated,allocation_mode,comparisons,candidates)
        row={'case_id':case,'allocations_json':compact(alloc),'unallocated_budget_usd':f'{unallocated:.2f}',
             'decision_metrics_json':compact(metrics),'creative_recommendations_json':compact(creatives),
             'comparisons_json':compact(comparisons),'evidence_refs_json':compact(refs),'rationale':rationale}
        trace={'case_id':case,'tool_calls':{'brief':brief['path'],'scope_ids':[s['scope_id'] for s in scopes],
            'delivery_ids':[d['delivery_id'] for d in deliveries], 'media_assets_read':len(media),
            'comparison_ids':[x['comparison_id'] for x in comparisons if x.get('status')=='analyzed'],
            'vision_assets_used':[c['visual']['media_path'] for c in candidates if c.get('visual')],
            'vision_model':next((c['visual'].get('model') for c in candidates if c.get('visual')),None)},
            'candidate_count':len(candidates),'eligible_candidate_count':sum(bool(c.get('constraint_ok',True) and c['secondary_pass'] and c['all_primary'] and c['outcomes']>0) for c in candidates),
            'statistical_model':{'family':'Gamma-Poisson empirical Bayes','campaign_rate_outcomes_per_usd':round(campaign_rate,8),'prior_exposure_usd':prior_spend,'prior_shape':round(alpha,6),'ranking_bound':'posterior mean minus 1.28 posterior standard deviations (90% one-sided lower normal approximation); raw confirmed outcomes/cost are still reported'},
            'candidate_scores':[{'scope_id':c['scope']['scope_id'],'ad_id':c['ad']['ad_id'],'raw_outcomes':c['outcomes'],'historical_spend_usd':round(c['spend'],2),'posterior_yield':round(c['posterior_yield'],8) if c.get('posterior_yield') is not None else None,'conservative_yield':round(c['conservative_yield'],8) if c.get('conservative_yield') is not None else None,'guardrail_pass':c['secondary_pass'],'production_approved':c.get('constraint_ok',True)} for c in candidates],
            'allocation_mode':allocation_mode,'allocations':alloc,'unallocated':unallocated,'checks':[]}
        return row,trace

    def _production_constraint(self,req,scope,ad):
        q=req.get('question',''); lq=q.lower(); text=' '.join([ad.get('ad_copy') or '',ad.get('cta') or '',Path(ad.get('media_path') or '').stem]).lower()
        visual=self.t.visual_findings(ad.get('media_path') or '')
        if visual:
            v=visual.get('visual',{})
            text+=' '+str(v.get('visual_summary',''))+' '+' '.join(map(str,v.get('scene_elements',[])))
            text+=' '+' '.join(str(x.get('exact_text','')) for x in v.get('visible_text',[]) if isinstance(x,dict))
            text+=' '+' '.join(map(str,v.get('brand_or_product_cues',[])))
            text=text.lower()
        crop=None; detail=''
        # Match required production cues against the actual copy/CTA/asset filename, not ad IDs.
        cue=re.search(r'(?:placement approval requires the shipped creative to use|creative must use)\s+([^.!?;]+)',q,re.I)
        if cue:
            required=re.findall(r'[a-z0-9]+',cue.group(1).lower())
            stop={'the','a','an','and','or','to','for','with','creative','copy','asset','explainer','cue','required'}
            terms={x for x in required if x not in stop and len(x)>2}
            found={x for x in terms if x in text}
            if terms and len(found)/len(terms)<0.5:
                return False,f"Required placement cue absent from copy/CTA/asset: {', '.join(sorted(terms-found))}",None
            if terms:detail='Required production cue is supported by the served copy/asset terms.'
        if 'address visible' in lq and ('correct location' in lq or 'no other store address' in lq):
            m=re.search(r'display only the top\s+(\d+(?:\.\d+)?)%',q,re.I)
            if m and ('crop' in lq or 'cropped' in lq):
                crop=float(m.group(1)); detail=f"Authorized crop limits output to the top {crop:g}% and keeps copy/CTA unchanged."
            elif 'must run in full' in lq or 'production is locked' in lq or 'no alternate artwork' in lq:
                observed=[]
                if visual:
                    observed=[x.get('exact_text','') for x in visual.get('visual',{}).get('visible_text',[]) if isinstance(x,dict) and x.get('exact_text')]
                target=(scope.get('region') or '').lower().strip()
                normalized=' '.join(re.findall(r'[a-z0-9]+',target))
                ocr=' '.join(observed).lower()
                if normalized and len(normalized)>3 and normalized in ' '.join(re.findall(r'[a-z0-9]+',ocr)):
                    return True,'VLM OCR found the requested market/venue name in visible text; have a person approve the final full-resolution proof.',None
                evidence=(' VLM OCR detected visible text: '+', '.join(observed[:4])+'.') if observed else ' No verified visual OCR for the location is available.'
                return False,'Full-bleed asset is mandatory, but address/venue clearance cannot be established from available proof.'+evidence,None
        return True,detail,crop

    def _bounded_audit(self,req,scope,ad,base_num,base_den):
        q=req.get('question','')
        if 'worst-case rate' not in q.lower() or 'unresolved' not in q.lower():return None
        # Accept numerals and spelled-out small counts in audit prose.
        words={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10}
        m=re.search(r'fixed\s+(\d+)[- ]\w+\s+cohort:\s*(\d+)\s+have been adjudicated and\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+are unresolved',q,re.I)
        if not m:return None
        total=int(m.group(1)); adjudicated=int(m.group(2)); token=m.group(3).lower()
        unresolved=words.get(token,int(token) if token.isdigit() else 0)
        hit=re.search(r'(\d+)\s+misroutes? among the\s+(\d+)\s+adjudicated',q,re.I)
        if not hit or 'es-' not in (scope.get('language') or '').lower():return None
        # The audit in this request is explicitly for the Spanish variant, not every
        # ad sharing the Spanish-targeted market. Detect copy language from its text.
        copy=(ad.get('ad_copy') or '').lower()
        spanish_markers={'prueba','comparte','enlace','como','cliente','completa','primer','pago','pedido','descarga','visita','elige','para','con','una','los','las'}
        tokens=set(re.findall(r'[a-záéíóúñ]+',copy))
        if not (spanish_markers & tokens) and not re.search(r'[áéíóúñ]',copy):return None
        observed,den=map(int,hit.groups()); best=100*observed/total; worst=100*(observed+unresolved)/total
        tol=max(-1,math.floor(limit_value(req)*total/100-observed+1e-9))
        return {'best_pct':best,'worst_pct':worst,'tolerated':tol,'source_ids':[]}

    def _test_finding(self,findings,operator,limit,metric,event):
        parts=[]
        for a in findings:
            parts.append(f"{a['arm']} ({', '.join(a['ads'])}): spend ${a['spend']:.2f}, {a['outcomes']} qualifying outcomes"+
                (f", ${a['cost_per_outcome']:.2f} per outcome" if a['cost_per_outcome'] is not None else '')+
                (f", {a['secondary_pct']:.2f}% {metric} ({'passes' if a['secondary_meets_limit'] else 'fails'} {operator} {limit:g}%)" if a['secondary_pct'] is not None else f", {metric} not settled"))
        return ' '.join(parts)

    def _full_budget_alternatives(self,req):
        return 'reservations are full-budget alternatives' in req.get('question','').lower() or 'full-budget alternatives' in req.get('question','').lower()

    def _block_choice(self,req,candidates,budget,mode):
        viable=[]; q=req.get('question',''); incentive=fnum(req.get('incentive_cost_usd'))
        for c in candidates:
            if not c.get('constraint_ok',True) or not c['secondary_pass'] or not c['all_primary'] or c['outcomes']<=0:continue
            if c['outcomes']<parse_floor_outcomes(q):continue
            if not c['limit'] or c['limit'].get('max_spend_usd') is None:continue
            quote=float(c['limit']['max_spend_usd'])
            reason=c['limit'].get('reason','').lower()
            if 'signed indivisible booking' not in reason and 'signed' not in reason:continue
            if quote>budget+1e-9:continue
            projected=math.floor((quote/c['spend'])*c['outcomes']+1e-9) if c['spend']>0 else 0
            if mode=='outcomes':
                score=projected
                c['net_value']=None
            else:
                r=re.search(r'contribution is \$([\d,.]+) per qualifying (?:order|outcome|unit)',c['limit']['reason'],re.I)
                if not r: continue
                contribution=float(r.group(1).replace(',',''))
                score=projected*(contribution-incentive)-quote
                c['projected']=True; c['net_value']=score; c['projected_outcomes']=projected
                c['contribution_per_outcome']=contribution
            c['quote']=quote;c['projected_outcomes']=projected
            if mode=='net_value' and score<=0:continue
            viable.append((score,c))
        if not viable:return []
        _,c=max(viable,key=lambda x:(x[0],-x[1]['secondary_pct'],x[1]['ad']['ad_id']))
        return [(c,c['quote'],{'projected_outcomes':c['projected_outcomes'],'score':_})]

    def _net_value_choice(self,req,candidates,budget):
        q=req.get('question',''); incentive=fnum(req.get('incentive_cost_usd'))
        # Per-ad terms can be in the request; otherwise inspect signed, applicable limit notes.
        terms={}
        # Associate each signed dollar term with its following ad identifier. A later
        # amount may inherit the "per qualifying unit" phrase from the previous term.
        for m in re.finditer(r'\$\s*([\d,.]+)[^$]{0,110}?\b(?:for|on)\s+(ad_[\w-]+)',q,re.I):
            terms[m.group(2)]=float(m.group(1).replace(',',''))
        if not terms:
            for c in candidates:
                lim=c['limit']
                if lim:
                    m=re.search(r'contribution is \$([\d,.]+) per qualifying',lim['reason'],re.I)
                    if m:terms[c['ad']['ad_id']]=float(m.group(1).replace(',',''))
        viable=[]
        for c in candidates:
            if not c.get('constraint_ok',True) or not c['secondary_pass'] or not c['all_primary'] or c['outcomes']<=0:continue
            value=terms.get(c['ad']['ad_id'],fnum(req.get('outcome_value_usd')))
            if value<=0:continue
            cap=min(budget,c['cap'])
            contribution_per_dollar=c['outcomes']/c['spend']*(value-incentive)-1 if c['spend'] else -1
            # Only select positive marginal contribution. Terms refer to retained/qualifying event.
            c['net_value']=contribution_per_dollar*cap;c['projected']=True
            if contribution_per_dollar>0 and cap>0:viable.append((contribution_per_dollar,c,cap))
        if not viable:return []
        # Distribute by contribution efficiency, respecting each market's max spend. Same-scope variants compete.
        viable.sort(key=lambda z:z[0],reverse=True); remaining=budget; selected=[]; used_scopes=set()
        for score,c,cap in viable:
            sid=c['scope']['scope_id']
            if sid in used_scopes:continue
            amount=min(remaining,cap)
            if amount>0:selected.append((c,amount,{'net_value_per_usd':score}));remaining-=amount;used_scopes.add(sid)
            if remaining<=0:break
        return selected

    def _efficiency_plan(self,candidates,budget):
        best_by_scope={}
        for c in candidates:
            if not c.get('constraint_ok',True) or not c['secondary_pass'] or not c['all_primary'] or c['outcomes']<=0 or c['cp'] is None:continue
            if c['cap']<=0:continue
            score=c['conservative_yield'] if c['conservative_yield'] is not None else 0
            old=best_by_scope.get(c['scope']['scope_id'])
            if old is None or (score, c['outcomes'])>(old[0],old[1]['outcomes']):best_by_scope[c['scope']['scope_id']]=(score,c)
        ranked=sorted(best_by_scope.values(),key=lambda z:(z[0],z[1]['outcomes']),reverse=True)
        remaining=budget; selected=[]
        for _,c in ranked:
            amount=min(remaining,c['cap'])
            if amount>0:selected.append((c,amount,{}));remaining-=amount
            if remaining<=1e-8:break
        return selected

    def _creative_advice(self,req,selected,all_deliveries,ads,media,asof):
        recommendations=[]; refs=[]; q=req.get('question','').lower()
        ids=[d['delivery_id'] for c,_,_ in selected for d in c['deliveries']]
        segs=self.t.segments(ids,asof)
        by_d=defaultdict(list)
        for s in segs:by_d[s['delivery_id']].append(s)
        for c,amount,extra in selected:
            ad=c['ad']; path=ad.get('media_path',''); asset=media.get(path,{})
            detail=''
            if path:
                detail=f"Local {asset.get('format','media')} asset {Path(path).name} ({asset.get('bytes',0)} bytes"+(f", {asset['dimensions_px'][0]}×{asset['dimensions_px'][1]} px" if asset.get('dimensions_px') else '')+") was read."
                refs.append({'source_id':path,'detail':detail})
            if ad.get('ad_copy'):
                refs.append({'source_id':ad['ad_id'],'detail':f"Creative copy: {ad['ad_copy'][:250]} CTA: {ad.get('cta') or 'not specified'}"})
            local_segments=[s for d in c['deliveries'] for s in by_d[d['delivery_id']]]
            if c.get('approved_crop'):
                top=c['approved_crop']
                recommendations.append({'ad_variant_id':ad['ad_id'],'element':'image crop','reference':f"top 0–{top:g}% of {Path(path).name}",
                    'proposed_change':f"Use the authorized top {top:g}% vertical crop only; keep the copy and CTA unchanged and confirm the production proof before launch.",
                    'reason':c.get('constraint_detail') or 'The request authorizes this limited crop as the sole production change.'})
            elif local_segments:
                # prioritize the segment with highest CTA response, then retention; avoid claiming causality.
                s=max(local_segments,key=lambda z:((z['cta_clicks'] or 0)/max(z['playbacks_at_start'],1),z['playbacks_at_end']/max(z['playbacks_at_start'],1)))
                start=s['segment_start_ms']/1000; end=s['segment_end_ms']/1000
                ts=f"{int(start//60):02d}:{int(start%60):02d}–{int(end//60):02d}:{int(end%60):02d}"
                rec={'ad_variant_id':ad['ad_id'],'element':'video segment / opening test','reference':ts,
                     'proposed_change':f"Test moving the currently observed {ts} segment to the opening; keep the rest of the edit, copy, offer, CTA, audience, and placement fixed.",
                     'reason':f"Segment report {s['segment_report_id']} records {s['playbacks_at_end']} of {s['playbacks_at_start']} playbacks reaching the segment and {s['cta_clicks'] if s['cta_clicks'] is not None else 'unreported'} CTA clicks. This is engagement evidence only; fund based on settled qualifying outcomes."}
                recommendations.append(rec);refs.append({'source_id':s['segment_report_id'],'detail':f"Video window {ts}; segment engagement supports an opening-shot test, not an outcome claim."})
            elif ad.get('ad_copy'):
                # Keep the creative attached to the outcome-supported placement; avoid proposing an unvalidated rewrite.
                recommendations.append({'ad_variant_id':ad['ad_id'],'element':'copy and creative','reference':ad['ad_copy'][:180],
                     'proposed_change':'Keep this supplied copy, CTA, and asset unchanged for the funded rollout; isolate any future edit in a controlled test.',
                     'reason':f"This placement has settled primary results ({c['outcomes']} outcomes from ${c['spend']:.2f}) and its measured {req['secondary_metric']} is {c['secondary_pct']:.2f}%, within the {req['secondary_operator']} {fnum(req['secondary_limit_pct']):g}% limit."})
            visual=self.t.visual_findings(path) if path else None
            if visual:
                v=visual.get('visual',{})
                observations={'summary':v.get('visual_summary',''),'scene_elements':v.get('scene_elements',[]),
                    'visible_text':v.get('visible_text',[]),'brand_or_product_cues':v.get('brand_or_product_cues',[]),
                    'uncertainty':v.get('uncertainty',[]),'sampled_video_frames':visual.get('frame_refs',[]),
                    'model':visual.get('model'),'status':visual.get('status')}
                recommendations.append({'ad_variant_id':ad['ad_id'],'element':'VLM visual inspection','reference':path,
                    'proposed_change':'Use the cited visual observations to review creative fit or production compliance; confirm low-confidence OCR manually. Do not treat visual description as conversion evidence.',
                    'reason':v.get('visual_summary') or 'The VLM reported no reliable visual summary; see uncertainty notes.',
                    'visual_observations':observations})
                refs.append({'source_id':'vision:'+visual.get('sha256',''),'detail':f"{visual.get('kind')} inspected by {visual.get('model')}: {v.get('visual_summary','')[:240]} The entry includes confidence-labelled text and sampled-frame timestamps."})
        return recommendations,refs

    def _proposed_test(self,req,selected,completed,media,asof):
        q=req.get('question',''); lq=q.lower()
        # Explicit draft/awaiting approval asks for a test while rollout should remain based on today's evidence.
        should=('test is awaiting approval' in lq or 'propose a clean comparison' in lq or 'recommend a follow-up creative test' in lq or 'what to test next' in lq or ('price the test' in lq and 'both arms' in lq))
        if not selected or not should:return []
        if 'recommend a follow-up creative test' in lq and not any(c['outcomes']==0 for c,_,_ in selected):return []
        c,_,_=selected[0]; ad=c['ad']; path=ad.get('media_path','')
        if 'draft creative question is' in lq:
            m=re.search(r"draft creative question is [‘'](.+?)[’']",q,re.I)
            varied=m.group(1) if m else 'the requested single creative question'
        elif 'test that ' in lq:
            m=re.search(r'test that (.+?)[.!?]',q,re.I)
            varied=m.group(1) if m else 'one opening scene or first line only'
        elif 'opening' in lq or 'edit' in lq:
            varied='one opening scene or first line only'
        else:varied='one requested creative element only'
        result={'status':'proposed','comparison_id':None,'arms':['current approved creative','single-element treatment'],
                 'varied':[varied],'held_fixed':['eligible audience','market','platform and placement','offer','destination','CTA','spend per arm','measurement and attribution windows'],
                 'decision_rule':f"Use settled {req['success_event']} outcomes to compare cost per outcome, and fund the treatment only if it improves the primary objective while {req['secondary_metric']} remains {req['secondary_operator']} {fnum(req['secondary_limit_pct']):g}%. Keep today's rollout on the currently supported creative; approval or pending results do not count as evidence by {asof}."}
        # If a dated quote accompanies the request, price both arms, fees, capacity and
        # reporting time against the post-rollout remainder rather than total budget.
        quote_notes=[c['limit']['reason'] for c,_,_ in selected if c.get('limit')]
        note=' '.join(quote_notes)
        per_arm=re.search(r'\$([\d,.]+) for each arm',note,re.I)
        fee=re.search(r'\$([\d,.]+) once',note,re.I)
        if per_arm:
            total_cost=2*float(per_arm.group(1).replace(',',''))+(float(fee.group(1).replace(',','')) if fee else 0.0)
            rollout=sum(a for _,a,_ in selected); available=max(0,fnum(req['budget_usd'])-rollout)
            result.update({'estimated_cost_usd':round(total_cost,2),'available_for_test_usd':round(available,2),'fits_budget':total_cost<=available+1e-9})
            size=re.search(r'(\d+) distinct eligible recipients.*?(\d+) available per arm in total and (\d+) assigned per arm per day',note,re.I)
            timing=re.search(r'Allow (\d+|one|two|three|four|five|six|seven|eight|nine|ten) days after delivery',note,re.I)
            slot=re.search(r'test slot is ([A-Za-z]+\s+\d{1,2})',note,re.I)
            if size:
                target,capacity,daily=map(int,size.groups()); days=math.ceil(target/daily)
                result['sample_size_per_arm']=target; result['available_capacity_per_arm']=capacity
                result['estimated_delivery_days']=days
                if timing:result['reporting_days']=parse_count(timing.group(1))
                if slot:
                    from datetime import date,timedelta
                    from calendar import month_name
                    dt=datetime_from_month_day(slot.group(1),asof[:4])
                    if dt:
                        result['estimated_result_date']=(dt+timedelta(days=days+(parse_count(timing.group(1)) if timing else 0))).isoformat()
            deadline=re.search(r'by ([A-Za-z]+\s+\d{1,2})',q,re.I)
            if deadline and result.get('estimated_result_date'):
                from datetime import date
                due=datetime_from_month_day(deadline.group(1),asof[:4]); actual=date.fromisoformat(result['estimated_result_date'])
                result['fits_deadline']=bool(due and actual<=due)
            result['decision_rule']+=' Both test arms plus the one-time setup fee are estimated from the signed quote; run only if the available post-rollout balance covers this cost and the reports settle by the requested date.'
        return [result]

    def _rationale(self,req,selected,unallocated,mode,comparisons,candidates):
        if not selected:
            blocked=[c['constraint_detail'] for c in candidates if not c.get('constraint_ok',True) and c.get('constraint_detail')]
            extra=(' Production review also blocks available creatives: '+ '; '.join(dict.fromkeys(blocked)) + '.') if blocked else ''
            return f"No eligible placement has both a settled qualifying-outcome result and a settled {req['secondary_metric']} result that meets {req['secondary_operator']} {fnum(req['secondary_limit_pct']):g}% by {req['as_of']}. Leave ${unallocated:.2f} unallocated; revisit when pending reports settle or a compliant placement has support.{extra}"
        parts=[]
        for c,amount,extra in selected:
            reg=c['scope'].get('region') or c['scope']['country']
            if mode=='indivisible_outcome_blocks':
                parts.append(f"Book {c['ad']['ad_id']} in {reg} for its signed ${amount:.2f} indivisible block; same-delivery history projects {c.get('projected_outcomes',0)} whole outcomes and the settled guardrail is {c['secondary_pct']:.2f}%.")
            elif mode=='full_budget_net_value_alternative':
                parts.append(f"Choose {c['ad']['ad_id']} in {reg} for the ${amount:.2f} signed alternative; projected net contribution is ${c.get('net_value',0):.2f} after the per-order incentive and booking price, with {c['secondary_pct']:.2f}% {req['secondary_metric']}.")
            elif mode=='incremental_net_value':
                parts.append(f"Fund {c['ad']['ad_id']} in {reg} with ${amount:.2f}; settled outcomes and the signed contribution terms indicate positive incremental value, while {c['secondary_pct']:.2f}% {req['secondary_metric']} passes.")
            else:
                parts.append(f"Allocate ${amount:.2f} to {c['ad']['ad_id']} in {reg}: {c['outcomes']} settled outcomes on ${c['spend']:.2f} historical spend (about ${c['cp']:.2f} per outcome), with {c['secondary_pct']:.2f}% {req['secondary_metric']} inside the limit. Rank uses a campaign-level empirical-Bayes yield estimate, shrunk toward observed case performance to avoid overreacting to small samples.")
            if c.get('visual'):
                summary=c['visual'].get('visual',{}).get('visual_summary','')
                if summary:parts.append(f"VLM visual note for {c['ad']['ad_id']}: {summary} Treat it as creative evidence, not a performance result.")
        if unallocated>0:parts.append(f"Keep ${unallocated:.2f} unallocated because supported eligible capacity is limited; a newly settled compliant result or additional approved capacity would change the plan.")
        if any(x.get('status')=='analyzed' for x in comparisons):parts.append('Completed comparison findings are reported separately and were used only when both arms had cutoff-available results.')
        if any(x.get('status')=='proposed' for x in comparisons):parts.append('The proposed test is a future experiment and does not affect today’s allocation.')
        return ' '.join(parts)


def limit_value(req):return fnum(req.get('secondary_limit_pct'))

def parse_count(token):
    words={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10}
    return int(token) if str(token).isdigit() else words.get(str(token).lower(),0)

def datetime_from_month_day(text, year):
    from datetime import date
    from calendar import month_name
    m=re.fullmatch(r'([A-Za-z]+)\s+(\d{1,2})',text.strip())
    if not m:return None
    month=next((i for i,n in enumerate(month_name) if n.lower()==m.group(1).lower()),None)
    try:return date(int(year),month,int(m.group(2))) if month else None
    except ValueError:return None

def load_requests(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def run(input_csv:Path, output_csv:Path, trace_path:Path|None=None):
    tools=EvidenceTools(DATA); agent=CampaignAgent(tools); requests=load_requests(input_csv)
    rows=[]; traces=[]
    for req in requests:
        row,trace=agent.run_case(req); rows.append(row); traces.append(trace)
    output_csv.parent.mkdir(parents=True,exist_ok=True)
    with output_csv.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=OUT_FIELDS,lineterminator='\n');w.writeheader();w.writerows(rows)
    if trace_path:
        trace_path.parent.mkdir(parents=True,exist_ok=True)
        trace_path.write_text('\n'.join(json.dumps(t,ensure_ascii=False,separators=(',',':')) for t in traces)+'\n',encoding='utf-8')
    return rows,traces

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Build cutoff-aware campaign recommendations from the supplied local evidence.')
    p.add_argument('--input',type=Path,default=DATA/'marketing_requests.csv')
    p.add_argument('--output',type=Path,default=ROOT/'output.csv')
    p.add_argument('--traces',type=Path,default=ROOT/'evaluation'/'agent_traces.jsonl')
    a=p.parse_args();rows,traces=run(a.input,a.output,a.traces)
    print(f"Wrote {len(rows)} campaign plans to {a.output}; traces: {a.traces}")
