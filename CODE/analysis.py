import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE/'v3_0'
WORK = HERE/'work'
LABELS = HERE/'topic_labels.json'
OUT_DIR = None

def _with_argv(name, fn, argv):
    saved = sys.argv
    sys.argv = [name] + [str(a) for a in argv]
    try:
        return fn()
    finally:
        sys.argv = saved

def _analyze():
    from pathlib import Path
    import argparse,json,re,hashlib
    import numpy as np,pandas as pd
    from scipy import sparse
    from scipy.spatial.distance import jensenshannon

    P=ROOT;R=P/'results';R.mkdir(exist_ok=True)
    PERIODS=['1995–1999','2000–2004','2005–2009','2010–2014','2015–2019','2020–2025']

    def truth(s):
     return s.astype(str).str.lower().isin(['1','true','yes','1.0']).to_numpy()

    def main(tag,bootstrap):
     config=json.loads((P/'model/runs'/f'{tag}_metadata.json').read_text())
     assert config['status']=='complete' and config['epoch_completed']==150, 'Wait for the fixed final primary checkpoint'
     assert config['mode']=='full' and config['k']==16 and config['seed']==0 and config['warmstart']=='nmf', 'Prespecified descriptive primary only'
     for field,name in [('metadata_sha256','metadata.csv'),('counts_sha256','counts_joint_full.npz'),('vocabulary_sha256','vocabulary_joint_full.json'),('freeze_marker_sha256','FINAL_FROZEN.json')]:
      assert config[field]==hashlib.sha256((P/'data'/name).read_bytes()).hexdigest(), ('Model input hash differs from definitive corpus',name)
     d=pd.read_csv(P/'data/metadata.csv',low_memory=False).fillna('')
     X=sparse.load_npz(P/'data/counts_joint_full.npz').tocsr()
     z=np.load(P/'model/runs'/f'{tag}_outputs.npz');theta=z['theta'].astype(float);beta=z['beta'].astype(float)
     assert int(z['epoch'])==150
     assert np.array_equal(z['doc_ids'],d.doc_id.to_numpy(str))
     assert len(d)==len(theta)==X.shape[0]
     assert np.allclose(theta.sum(1),1,atol=1e-5)
     eligible=truth(d.eligible_primary);h=d.loc[eligible].copy()
     K=theta.shape[1];topics=[f'T{k+1:02}' for k in range(K)];T=beta.shape[0];assert T==6
     h[topics]=theta[eligible]
     token_col='tokens_historical_full' if 'tokens_historical_full' in h else 'model_tokens'
     h['retained_tokens']=pd.to_numeric(h[token_col])
     h.to_csv(R/'joint_article_topics.csv',index=False)
     g=h.groupby('treaty_id',sort=True);tr=g[topics].mean()
     fields=[c for c in ['treaty_name','year','period','split','family_id','instrument_type','is_continuity','is_accession','source_origin','date_conflict','us_party','eu_party','efta_party','uk_party','case_label'] if c in h]
     tr=g[fields].first().join(tr);tr['articles']=g.size();tr['tokens']=g.retained_tokens.sum();tr=tr.reset_index()
     if 'family_id' not in tr:tr['family_id']=tr.treaty_id
     for c in ['is_continuity','is_accession','date_conflict','us_party','eu_party','efta_party','uk_party']:
      tr[c]=truth(tr[c]) if c in tr else False
     tr.to_csv(R/'joint_treaty_topics.csv',index=False)
     vocab=np.array(json.loads((P/'data/vocabulary_joint_full.json').read_text()))
     cp=np.asarray(X[eligible].sum(0)).ravel();cp=cp/cp.sum();words=[];lex=[];shifts=[]
     for k in range(K):
      union=set()
      for t in range(T):
       b=beta[t,k];rel=.6*np.log(b+1e-15)+.4*np.log((b+1e-15)/(cp+1e-15))
       for ranking,order in [('probability',np.argsort(-b)[:30]),('relevance',np.argsort(-rel)[:30])]:
        for rank,v in enumerate(order,1):words.append(dict(topic=topics[k],period=t,ranking=ranking,rank=rank,word=vocab[v],probability=b[v],relevance=rel[v]))
       union.update(np.argsort(-b)[:12])
      for v in union:
       for t in range(T):lex.append(dict(topic=topics[k],period=t,word=vocab[v],probability=beta[t,k,v]))
      shifts.append(dict(topic=topics[k],jensen_shannon_divergence_bits=float(jensenshannon(beta[0,k],beta[-1,k],base=2)**2)))
     pd.DataFrame(words).to_csv(R/'topic_words.csv',index=False);pd.DataFrame(lex).to_csv(R/'lexical_paths.csv',index=False);pd.DataFrame(shifts).to_csv(R/'lexical_shift.csv',index=False)
     
     a=tr[topics].to_numpy();period=tr.period.to_numpy(int)
     families,fi=np.unique(tr.family_id.to_numpy(str),return_inverse=True);F=len(families)
     controls=np.column_stack([np.ones(len(tr)),*[period==t for t in range(1,T)],np.log(tr.tokens.to_numpy(float)),tr[['us_party','eu_party','efta_party','uk_party','is_continuity','is_accession']].to_numpy(float)])
     coef=np.linalg.lstsq(controls,a,rcond=None)[0]
     rng=np.random.default_rng(20261122);boot=np.empty((bootstrap,T,K));adjusted=np.empty((bootstrap,K));lateadjusted=np.empty((bootstrap,K))
     for b in range(bootstrap):
      weights=np.bincount(rng.integers(0,F,F),minlength=F)[fi].astype(float)
      for t in range(T):
       m=period==t;boot[b,t]=np.average(a[m],axis=0,weights=weights[m]) if weights[m].sum() else np.nan
      sw=np.sqrt(weights);fit=np.linalg.lstsq(controls*sw[:,None],a*sw[:,None],rcond=None)[0];adjusted[b]=fit[T-1];lateadjusted[b]=fit[T-1]-fit[3]
     means=np.array([a[period==t].mean(0) for t in range(T)]);lo,hi=np.nanquantile(boot,[.025,.975],axis=0);pre=[]
     for t in range(T):
      for k in range(K):pre.append(dict(topic=topics[k],period=t,period_label=PERIODS[t],mean=means[t,k],lo=lo[t,k],hi=hi[t,k],treaties=int((period==t).sum()),families=int(tr.loc[period==t,'family_id'].nunique())))
     pd.DataFrame(pre).to_csv(R/'joint_prevalence.csv',index=False)
     contrasts=[]
     for label,start,adj,pointadj in [('first_to_last',0,adjusted,coef[T-1]),('pre2015_to_last',3,lateadjusted,coef[T-1]-coef[3])]:
      raw=means[-1]-means[start];rl,ru=np.nanquantile(boot[:,-1]-boot[:,start],[.025,.975],axis=0);al,au=np.nanquantile(adj,[.025,.975],axis=0)
      for k in range(K):contrasts.append(dict(contrast=label,topic=topics[k],first=means[start,k],last=means[-1,k],change_pp=100*raw[k],lo_pp=100*rl[k],hi_pp=100*ru[k],adjusted_pp=100*pointadj[k],adjusted_lo_pp=100*al[k],adjusted_hi_pp=100*au[k]))
     pd.DataFrame(contrasts).to_csv(R/'temporal_contrasts.csv',index=False)
     sensitivity=[]
     masks={'all':np.ones(len(h),bool)}
     for flag,name in [('is_continuity','exclude_continuity'),('is_accession','exclude_accessions'),('date_conflict','exclude_date_conflicts')]:
      if flag in h:masks[name]=~truth(h[flag])
     if 'is_continuity' in h and 'is_accession' in h:masks['exclude_continuity_and_accessions']=~(truth(h.is_continuity)|truth(h.is_accession))
     scope_frames={scope:h.loc[mask] for scope,mask in masks.items()}
     if 'eligible_short_sensitivity' in d:
      short=truth(d.eligible_short_sensitivity);hs=d.loc[short].copy();hs[topics]=theta[short];hs['retained_tokens']=pd.to_numeric(hs[token_col]);scope_frames['include_shorter_articles_fixed_representation']=hs
     for scope,hh in scope_frames.items():
      for t in range(T):
       q=hh[hh.period.eq(t)]
       if len(q)==0:continue
       vals={'treaty_equal':q.groupby('treaty_id')[topics].mean().mean().to_numpy(),'article_equal':q[topics].mean().to_numpy(),'token':np.average(q[topics],axis=0,weights=q.retained_tokens)}
       for weighting,arr in vals.items():
        for k in range(K):sensitivity.append(dict(scope=scope,period=t,weighting=weighting,topic=topics[k],mean=arr[k],articles=len(q),treaties=q.treaty_id.nunique()))
     pd.DataFrame(sensitivity).to_csv(R/'aggregation_sensitivity.csv',index=False)
     
     texts={r['doc_id']:r['text'] for r in (json.loads(line) for line in (P/'data/articles_all.jsonl').open())}
     reps=[];diverse=[]
     def evidence(row,k,t=None):
      out={c:row[c] for c in ['doc_id','treaty_id','treaty_name','year','chapter','article','article_title']};out.update(topic=topics[k],weight=row[topics[k]],text=texts[row.doc_id])
      for c in ['source','source_page_start','source_page_end','instrument_type','family_id']:
       if c in row:out[c]=row[c]
      if t is not None:out['period']=t
      return out
     for k in range(K):
      for _,row in h.sort_values(topics[k],ascending=False).drop_duplicates('treaty_id').head(10).iterrows():reps.append(evidence(row,k))
      for t in range(T):
       used=set();sets=[];n=0
       for _,row in h[h.period.eq(t)].sort_values(topics[k],ascending=False).head(500).iterrows():
        family=row.get('family_id',row.treaty_id)
        if family in used:continue
        ss=set(re.findall(r'[a-z]+',texts[row.doc_id].lower()))
        if any(len(ss&old)/max(len(ss|old),1)>.85 for old in sets):continue
        diverse.append(evidence(row,k,t));used.add(family);sets.append(ss);n+=1
        if n>=4:break
     pd.DataFrame(reps).to_csv(R/'representative_articles.csv',index=False);pd.DataFrame(diverse).to_csv(R/'period_diverse_articles.csv',index=False)
     if 'label' in h:h.groupby('label')[topics].mean().to_csv(R/'chapter_topic_crosswalk.csv')
     
     cases=[]
     if 'case_label' in h:
      for label,dd in h[h.case_label.ne('')].groupby('case_label'):
       vals={'article':dd[topics].mean().to_numpy(),'token':np.average(dd[topics],axis=0,weights=dd.retained_tokens)}
       chapter=dd['chapter'].replace('',np.nan).fillna(dd['article'].astype(str).str.split('.').str[0]);tmp=dd[topics].copy();tmp['unit']=chapter.to_numpy();vals['chapter']=tmp.groupby('unit')[topics].mean().mean().to_numpy()
       for weighting,arr in vals.items():
        for k in range(K):cases.append(dict(treaty=label,scope='joint_fit',weighting=weighting,topic=topics[k],mean=arr[k],articles=len(dd)))
     pd.DataFrame(cases).to_csv(R/'case_profiles.csv',index=False)
     summary=dict(version='3.0',tag=tag,K=K,periods=PERIODS,articles=len(h),treaties=len(tr),families=F,bootstrap=bootstrap,bootstrap_unit='treaty family',interval_scope='Conditional on the fitted representation; exploratory, no model-estimation uncertainty or simultaneous adjustment',controls=['period','log_retained_tokens','US','EU','EFTA','UK','continuity','accession'],period_counts=[dict(period=t,treaties=int((period==t).sum()),articles=int(h.period.eq(t).sum())) for t in range(T)])
     (R/'substantive_analysis_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

    if True:
     ap=argparse.ArgumentParser();ap.add_argument('--tag',default='DETM_structured_full_k16_s0_nmf');ap.add_argument('--bootstrap',type=int,default=2000);args=ap.parse_args();main(args.tag,args.bootstrap)

def _baselines():
    import os
    for _name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[_name]='1'
    import argparse,hashlib,json,platform,time
    from pathlib import Path
    import joblib,numpy as np,pandas as pd,sklearn
    from scipy import sparse
    from scipy.optimize import linear_sum_assignment
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize
    OUT=ROOT/'results/baselines'

    def sha_file(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def sha_mask(mask):return hashlib.sha256(np.asarray(mask,dtype=np.uint8).tobytes()).hexdigest()
    def atomic_json(path,data):
        tmp=path.with_name(path.name+f'.{time.time_ns()}.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=True));tmp.replace(path)
    def validate_marker(tag):
        marker=json.loads((OUT/f'{tag}_COMPLETE.json').read_text())
        assert marker.get('completed') is True, tag
        for field,suffix in [('model_sha256','.joblib'),('outputs_sha256','_outputs.npz'),('config_sha256','_config.json')]:
            path=OUT/(tag+suffix)
            assert path.is_file() and sha_file(path)==marker[field], (tag,field)
        for suffix in ['_metrics.json','_words.csv']:
            assert (OUT/(tag+suffix)).is_file(), (tag,'Missing completed artifact',suffix)
        return marker

    def boolean(series):
        if series.dtype==bool:return series.to_numpy()
        values=series.astype(str).str.lower()
        assert values.isin(['true','false','1','0']).all(),series.name
        return values.isin(['true','1']).to_numpy()
    def load_space(args,mode):
        data=args.data_dir;frozen=data/'FINAL_FROZEN.json'
        if not frozen.is_file():raise RuntimeError('Wait for corpus FINAL_FROZEN.json before fitting.')
        frozen_info=json.loads(frozen.read_text())
        metadata_path=data/args.metadata
        counts_name={'descriptive':args.descriptive_counts,'benchmark':args.benchmark_counts,'light':args.light_counts}[mode]
        counts_path=data/counts_name
        vocabulary_path=data/counts_name.replace('counts_','vocabulary_').replace('.npz','.json')
        d=pd.read_csv(metadata_path,keep_default_na=False,low_memory=False)
        x=sparse.load_npz(counts_path).tocsr().astype(np.float64)
        v=json.loads(vocabulary_path.read_text())
        assert isinstance(v,list),('Expected ordered vocabulary list',vocabulary_path)
        assert len(d)==x.shape[0] and len(v)==x.shape[1]
        assert d.doc_id.is_unique
        assert np.all(x.data>=0) and np.allclose(x.data,np.round(x.data))
        eligibility=args.benchmark_eligibility if mode=='benchmark' else args.primary_eligibility
        eligible=boolean(d[eligibility]);fit=eligible & d[args.split_column].eq('train').to_numpy() if mode=='benchmark' else eligible.copy()
        assert fit.any()
        assert d.loc[fit,args.period_column].nunique()==args.expected_periods, 'Unexpected temporal cohort count'
        assert np.asarray(x[fit].sum(1)).ravel().sum()>0
        ids=d.doc_id.astype(str).to_numpy()
        provenance=dict(mode='benchmark' if mode=='benchmark' else 'descriptive',feature_space=mode,
            metadata_file=str(metadata_path),metadata_sha256=sha_file(metadata_path),
            counts_file=str(counts_path),counts_sha256=sha_file(counts_path),
            vocabulary_file=str(vocabulary_path),vocabulary_sha256=sha_file(vocabulary_path),
            frozen_manifest_sha256=sha_file(frozen),doc_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
            eligibility_column=eligibility,eligible_mask_sha256=sha_mask(eligible),fit_mask_sha256=sha_mask(fit),
            eligible_documents=int(eligible.sum()),fit_documents=int(fit.sum()),all_documents=len(d),vocabulary_size=len(v),
            fit_zero_token_documents=int(np.count_nonzero(np.asarray(x[fit].sum(1)).ravel()==0)),
            feature_fit_scope='train_only' if mode=='benchmark' else 'full_eligible_joint_descriptive',
            split_column=args.split_column,period_column=args.period_column,expected_periods=args.expected_periods,
            fit_period_counts={str(k):int(n) for k,n in d.loc[fit,args.period_column].value_counts().sort_index().items()})
        assert frozen_info.get('row_count',len(d))==len(d), 'Frozen row count mismatch'
        for source_path,field in [(metadata_path,'metadata_sha256'),(counts_path,'counts_sha256'),(vocabulary_path,'vocabulary_sha256')]:
            expected=frozen_info.get('hashes',{}).get(source_path.name)
            assert expected is not None and expected==provenance[field], ('Frozen input hash mismatch',source_path.name)
        assert frozen_info.get('doc_id_sha256')==provenance['doc_ids_sha256'], 'Frozen document ID hash mismatch'
        if mode=='benchmark':
            for family_col in ['family_id','agreement_family_id','family_group']:
                if family_col in d:
                    sets={s:set(d.loc[eligible & d[args.split_column].eq(s).to_numpy(),family_col]) for s in ['train','validation','test']}
                    assert not any(sets[a]&sets[b] for a,b in [('train','validation'),('train','test'),('validation','test')]),family_col
                    provenance['family_disjoint_column']=family_col
                    break
        return d,x,v,fit,eligible,provenance

    def npmi(beta,counts,n=10):
        top=np.argsort(beta,axis=1)[:,-n:];terms=np.unique(top)
        binary=(counts[:,terms]>0).astype(np.float64);df=np.asarray(binary.mean(0)).ravel()
        co=(binary.T@binary).toarray()/counts.shape[0];lookup=dict(zip(terms,range(len(terms))))
        topic_values=[]
        for topic in top:
            pairs=[]
            for a in range(n):
                for b in range(a):
                    i,j=lookup[topic[a]],lookup[topic[b]];p=co[i,j]
                    pairs.append(float(np.log(p/(df[i]*df[j]))/-np.log(p)) if 0<p<1 else (-1. if p==0 else 0.))
            topic_values.append(float(np.mean(pairs)))
        return float(np.mean(topic_values)),float(len(terms)/top.size),topic_values

    def export_words(beta,counts,vocab,tag):
        freq=np.asarray(counts.sum(0)).ravel().astype(float)+1e-12;freq/=freq.sum();records=[]
        for k,weights in enumerate(beta):
            relevance=.6*np.log(weights+1e-30)+.4*np.log((weights+1e-30)/freq)
            for ranking,scores in [('probability',weights),('relevance_lambda_0.6',relevance)]:
                for rank,j in enumerate(np.argsort(scores)[::-1][:25],1):
                    records.append(dict(topic=k+1,ranking=ranking,rank=rank,term=vocab[j],probability=float(weights[j]),lift=float(weights[j]/freq[j])))
        pd.DataFrame(records).to_csv(OUT/f'{tag}_words.csv',index=False)

    def fit_reference(args,mode,k,seed):
        d,x,v,fit,eligible,provenance=load_space(args,mode)
        tag=('LDA_benchmark' if mode=='benchmark' else ('LDA_desc_light' if mode=='light' else 'LDA_desc'))+f'_k{k}_s{seed}'
        complete_path=OUT/f'{tag}_COMPLETE.json'
        config=dict(model='sklearn batch variational LDA',sklearn=sklearn.__version__,k=k,seed=seed,
            max_iter=40,max_doc_update_iter=80,learning_method='batch',doc_topic_prior=1/k,topic_word_prior=1/k,
            n_jobs=1,evaluate_every=-1,tag=tag,**provenance)
        fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest();config['fit_fingerprint']=fingerprint
        if complete_path.exists():
            previous=validate_marker(tag)
            if previous['fit_fingerprint']!=fingerprint:raise RuntimeError('Completed run does not match frozen inputs: '+tag)
            print('REUSE_COMPLETED',tag,flush=True);return json.loads((OUT/f'{tag}_metrics.json').read_text())
        config_path=OUT/f'{tag}_config.json'
        if config_path.exists() and json.loads(config_path.read_text()).get('fit_fingerprint')!=fingerprint:
            raise RuntimeError('Incomplete run has different frozen inputs: '+tag)
        atomic_json(config_path,config)
        model_path=OUT/f'{tag}.joblib';checkpoint_path=OUT/f'{tag}_training_checkpoint.json'
        started=time.time();training_seconds=0.
        if model_path.exists() and checkpoint_path.exists():
            checkpoint=json.loads(checkpoint_path.read_text())
            assert checkpoint['fit_fingerprint']==fingerprint, 'Stale trained-model checkpoint'
            assert checkpoint['model_sha256']==sha_file(model_path), 'Trained-model checkpoint hash mismatch'
            model=joblib.load(model_path);training_seconds=checkpoint['training_seconds']
            print('RESUME_TRAINED_MODEL',tag,flush=True)
        else:
            print('START_FRESH_FIT',tag,'N',int(fit.sum()),'V',x.shape[1],flush=True)
            model=LatentDirichletAllocation(n_components=k,learning_method='batch',max_iter=40,max_doc_update_iter=80,
                doc_topic_prior=1/k,topic_word_prior=1/k,random_state=seed,n_jobs=1,evaluate_every=-1,verbose=0)
            model.fit(x[fit]);training_seconds=time.time()-started
            tmp=model_path.with_suffix('.joblib.tmp');joblib.dump(model,tmp,compress=3);tmp.replace(model_path)
            atomic_json(checkpoint_path,dict(training_seconds=training_seconds,fit_fingerprint=fingerprint,model_sha256=sha_file(model_path),completed_iterations=int(model.n_iter_)))
        beta=normalize(model.components_,norm='l1',axis=1);theta=model.transform(x)
        coherence,diversity,topic_coherence=npmi(beta,x[fit])
        outputs=dict(beta=beta.astype(np.float32),theta=theta.astype(np.float32),doc_ids=d.doc_id.to_numpy(str),fit_mask=fit,eligible_mask=eligible)
        output_path=OUT/f'{tag}_outputs.npz';tmp=output_path.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**outputs)
        tmp.replace(output_path);export_words(beta,x[fit],v,tag)
        metrics={**config,'training_npmi10':coherence,'diversity10':diversity,'topic_npmi10':topic_coherence,
            'training_seconds':training_seconds,'current_process_seconds':time.time()-started,'final_n_iter':int(model.n_iter_),
            'max_mean_topic_share':float(theta[fit].mean(0).max()),'completion_scoring':'Independent validation pipeline loads joblib and persisted shared halves seed20261122; no independent split here.'}
        atomic_json(OUT/f'{tag}_metrics.json',metrics)
        
        atomic_json(complete_path,dict(tag=tag,fit_fingerprint=fingerprint,mode=config['mode'],fit_mask_sha256=sha_mask(fit),
            model_sha256=sha_file(model_path),outputs_sha256=sha_file(output_path),config_sha256=sha_file(config_path),completed=True))
        print('FIT_COMPLETE',tag,'NPMI',coherence,'diversity',diversity,'seconds',round(time.time()-started,1),flush=True)
        return metrics

    def summarize():
        records=[json.loads(p.read_text()) for p in sorted(OUT.glob('*_metrics.json')) if (OUT/(p.name.replace('_metrics.json','_COMPLETE.json'))).exists()]
        summary_tmp=OUT/f'run_summary.{time.time_ns()}.tmp'
        pd.DataFrame(records).to_csv(summary_tmp,index=False);summary_tmp.replace(OUT/'run_summary.csv')
        tags=[f'LDA_desc_k16_s{s}' for s in range(3)]
        if all((OUT/f'{t}_COMPLETE.json').exists() for t in tags):
            results=[]
            for i,a in enumerate(tags):
                aa=np.load(OUT/f'{a}_outputs.npz')['beta']
                for b in tags[i+1:]:
                    bb=np.load(OUT/f'{b}_outputs.npz')['beta'];sim=cosine_similarity(aa,bb);ia,ib=linear_sum_assignment(-sim)
                    results.append(dict(run_a=a,run_b=b,aligned_mean_cosine=float(sim[ia,ib].mean()),matched_topic_b_for_a=json.dumps(ib.tolist())))
            stability_tmp=OUT/f'lda16_seed_stability.{time.time_ns()}.tmp'
            pd.DataFrame(results).to_csv(stability_tmp,index=False);stability_tmp.replace(OUT/'lda16_seed_stability.csv')
        atomic_json(OUT/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__))

    def verify(args):
        rows=[]
        for complete in sorted(OUT.glob('*_COMPLETE.json')):
            tag=complete.name.replace('_COMPLETE.json','');validate_marker(tag);c=json.loads((OUT/f'{tag}_config.json').read_text())
            mode='benchmark' if c['mode']=='benchmark' else c['feature_space']
            d,x,v,fit,eligible,prov=load_space(args,mode);a=np.load(OUT/f'{tag}_outputs.npz')
            assert np.array_equal(a['doc_ids'],d.doc_id.to_numpy(str)),tag
            assert a['theta'].shape==(len(d),c['k']) and a['beta'].shape==(c['k'],len(v)),tag
            assert np.array_equal(a['fit_mask'],fit) and np.array_equal(a['eligible_mask'],eligible),tag
            assert sha_mask(fit)==c['fit_mask_sha256'],tag
            for field in ['metadata_sha256','counts_sha256','vocabulary_sha256']:
                assert prov[field]==c[field],(tag,field)
            for key in ['beta','theta']:
                assert np.isfinite(a[key]).all() and np.allclose(a[key].sum(-1),1,atol=2e-5),(tag,key)
            model=joblib.load(OUT/f'{tag}.joblib')
            assert model.n_iter_==40 and model.n_components==c['k'],tag
            assert model.components_.shape==(c['k'],len(v)),tag
            assert model.doc_topic_prior==1/c['k'] and model.topic_word_prior==1/c['k'],tag
            rows.append(dict(tag=tag,all_rows_aligned=True,masks_match_frozen_metadata=True,finite_normalized_beta_theta=True,forty_iterations_and_priors_verified=True))
        expected=7 if (args.data_dir/args.light_counts).is_file() else 6
        assert len(rows)==expected, ('Expected completed fixed-reference runs',expected,len(rows))
        atomic_json(OUT/'verification.json',dict(runs=rows,completed_count=len(rows),expected_count=expected))
        print('VERIFIED',len(rows),'completed runs',flush=True)

    def main():
        ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['descriptive','benchmark','light','secondary','worker_a','worker_b','worker_c','all','verify'],default='all')
        ap.add_argument('--expected-periods',type=int,default=6)
        ap.add_argument('--data-dir',type=Path,default=ROOT/'data');ap.add_argument('--metadata',default='metadata.csv')
        ap.add_argument('--descriptive-counts',default='counts_joint_full.npz');ap.add_argument('--benchmark-counts',default='counts_benchmark.npz');ap.add_argument('--light-counts',default='counts_joint_light_boilerplate.npz')
        ap.add_argument('--primary-eligibility',default='eligible_primary');ap.add_argument('--benchmark-eligibility',default='eligible_benchmark');ap.add_argument('--split-column',default='split');ap.add_argument('--period-column',default='period')
        args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
        worker_plans={
            'worker_a':[('benchmark',16,0),('descriptive',16,0),('descriptive',8,0)],
            'worker_b':[('descriptive',24,0),('descriptive',16,1)],
            'worker_c':[('descriptive',16,2),('light',16,0)],
        }
        if args.stage in worker_plans:
            for mode,k,seed in worker_plans[args.stage]:
                if mode=='light' and not (args.data_dir/args.light_counts).is_file():continue
                fit_reference(args,mode,k,seed);summarize()
        if args.stage=='secondary':
            fit_reference(args,'descriptive',16,2);summarize()
            if (args.data_dir/args.light_counts).is_file():fit_reference(args,'light',16,0);summarize()
        if args.stage in ['benchmark','all']:fit_reference(args,'benchmark',16,0);summarize()
        if args.stage in ['descriptive','all']:
            for k,seed in [(16,0),(8,0),(24,0),(16,1),(16,2)]:fit_reference(args,'descriptive',k,seed);summarize()
        if args.stage in ['light','all'] and (args.data_dir/args.light_counts).is_file():fit_reference(args,'light',16,0);summarize()
        if args.stage=='verify':verify(args)
    if True:main()

def _phase1():
    import sys, os, json
    import numpy as np, pandas as pd
    from scipy import sparse
    from scipy.spatial.distance import jensenshannon

    ROOT, OUT = sys.argv[1], sys.argv[2]
    V = str(ROOT); os.makedirs(OUT, exist_ok=True)
    T, K = 6, 16
    TOP = [f"T{k:02d}" for k in range(1, K + 1)]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    FOCUS = ["T03", "T08", "T06", "T12", "T15", "T11"]
    B = 2000
    b01 = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"])

    meta = pd.read_csv(f"{V}/data/metadata.csv", usecols=["doc_id", "treaty_id", "year", "period", "source_origin", "tokens_joint_full", "family_id"])
    meta["doc_id"] = meta.doc_id.astype(str)
    z = np.load(f"{V}/model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz", allow_pickle=False)
    fit = z["fit_mask"].astype(bool); ids = z["doc_ids"].astype(str)
    th = pd.DataFrame(z["theta"][fit], columns=TOP); th["doc_id"] = ids[fit]
    art = th.merge(meta, on="doc_id", how="left", validate="one_to_one")
    assert art.treaty_id.notna().all()
    tr = pd.read_csv(f"{V}/results/joint_treaty_topics.csv")
    for c in ["is_continuity", "is_accession", "us_party", "eu_party", "efta_party", "uk_party"]: tr[c] = b01(tr[c]).astype(float)

    
    inst = art.groupby("treaty_id")[TOP].mean()
    chk = tr.set_index("treaty_id")[TOP].loc[inst.index]
    assert np.allclose(inst.to_numpy(), chk.to_numpy(), atol=1e-9), "instrument shares do not reproduce"
    report = {"check_instrument_shares_reproduce_archive": True}

    
    tok = art.tokens_joint_full.to_numpy(float)
    A = art[TOP].mul(1.0).groupby(art.treaty_id).sum()
    Tk = art[TOP].mul(tok, axis=0).groupby(art.treaty_id).sum()
    n_art = art.groupby("treaty_id").size(); n_tok = art.groupby("treaty_id").tokens_joint_full.sum()
    per = tr.set_index("treaty_id").period.loc[A.index]
    rows = []
    for t in range(T):
        m = per == t
        for k in TOP:
            rows.append(dict(period=PL[t], topic=k, share_pct=100 * inst.loc[m, k].mean(), topic_weighted_articles=A.loc[m, k].mean(),
                             topic_weighted_tokens=Tk.loc[m, k].mean(), instruments_with_ge1_article_equiv=100 * (A.loc[m, k] >= 1).mean()))
    s1 = pd.DataFrame(rows); s1.to_csv(f"{OUT}/S1_absolute_allocation.csv", index=False)
    lens = pd.DataFrame([dict(period=PL[t], instruments=int((per == t).sum()), mean_articles=n_art[per == t].mean(), median_articles=n_art[per == t].median(),
                              mean_tokens=n_tok[per == t].mean(), median_tokens=n_tok[per == t].median()) for t in range(T)])
    lens.to_csv(f"{OUT}/S1_length_by_period.csv", index=False)
    from scipy.stats import spearmanr
    corr = {k: round(spearmanr(np.log(n_tok.loc[inst.index]), inst[k])[0], 3) for k in TOP}
    report["S1_spearman_logtokens_vs_share"] = corr

    
    C = np.load(f"{V}/data/counts_joint_full.npz", allow_pickle=False)
    X = sparse.csr_matrix((C["data"], C["indices"], C["indptr"]), shape=tuple(C["shape"]))
    vocab = json.load(open(f"{V}/data/vocabulary_joint_full.json"))
    vidx = {w: i for i, w in enumerate(vocab)}
    row_of = {d: i for i, d in enumerate(pd.read_csv(f"{V}/data/metadata.csv", usecols=["doc_id"]).doc_id.astype(str))}
    rows_fit = np.array([row_of[d] for d in art.doc_id])
    Xf = X[rows_fit]
    assert np.allclose(np.asarray(Xf.sum(1)).ravel(), art.tokens_joint_full.to_numpy(), atol=0.5), "count rows misaligned"
    sel = json.load(open(f"{V}/editorial/figure_selection.json"))["lexical"]
    beta0 = z["beta"]
    align = pd.read_csv(f"{V}/model/seed_topic_alignment.csv")
    seedbeta = {s: np.load(f"{V}/model/runs/DETM_structured_full_k16_s{s}_nmf_outputs.npz", allow_pickle=False)["beta"] for s in (1, 2)}
    def matched(seed, ki):
        r = align[(align.seed == seed) & (align.primary_topic == ki + 1)].iloc[0]
        return int(r.matched_native_topic) - 1, float(r.assigned_cosine)
    rows = []
    period_arr = art.period.to_numpy(int)
    for g in sel:
        k = g["topic"]; ki = TOP.index(k); w_k = art[k].to_numpy()
        for w in g["words"]:
            v = vidx[w]; col = np.asarray(Xf[:, v].todense()).ravel()
            for t in range(T):
                m = period_arr == t
                rows.append(dict(topic=k, word=w, period=PL[t],
                                 model_beta_pct=100 * beta0[t, ki, v],
                                 seed1_beta_pct=100 * seedbeta[1][t, matched(1, ki)[0], v], seed1_cos=matched(1, ki)[1],
                                 seed2_beta_pct=100 * seedbeta[2][t, matched(2, ki)[0], v], seed2_cos=matched(2, ki)[1],
                                 rank_in_topic=int((beta0[t, ki] > beta0[t, ki, v]).sum()) + 1,
                                 doc_freq_pct=100 * (col[m] > 0).mean(),
                                 per_10k_tokens=1e4 * col[m].sum() / tok[m].sum(),
                                 topic_weighted_per_10k=1e4 * (w_k[m] * col[m]).sum() / (w_k[m] * tok[m]).sum()))
    s2 = pd.DataFrame(rows)
    
    al = pd.read_csv(f"{V}/model/seed_topic_alignment.csv")
    report["S2_alignment_columns"] = al.columns.tolist()
    s2.to_csv(f"{OUT}/S2_observed_vs_model_terms.csv", index=False)
    
    rows = []
    for ki, k in enumerate(TOP):
        for t in range(T - 1):
            a, b = beta0[t, ki], beta0[t + 1, ki]
            ta, tb = set(np.argsort(-a)[:10]), set(np.argsort(-b)[:10])
            rows.append(dict(topic=k, pair=f"{PL[t]}→{PL[t+1]}", jsd_bits=jensenshannon(a, b, base=2) ** 2, top10_overlap=len(ta & tb)))
        a, b = beta0[0, ki], beta0[-1, ki]
        rows.append(dict(topic=k, pair="first→last", jsd_bits=jensenshannon(a, b, base=2) ** 2, top10_overlap=len(set(np.argsort(-a)[:10]) & set(np.argsort(-b)[:10]))))
    pd.DataFrame(rows).to_csv(f"{OUT}/S2_topic_continuity.csv", index=False)

    
    a = tr[TOP].to_numpy(); period = tr.period.to_numpy(int)
    fam, fi = np.unique(tr.family_id.astype(str), return_inverse=True); F = len(fam)
    Xc = np.column_stack([np.ones(len(tr)), *[period == t for t in range(1, T)], np.log(tr.tokens.to_numpy(float)),
                          tr[["us_party", "eu_party", "efta_party", "uk_party", "is_continuity", "is_accession"]].to_numpy(float)])
    rng = np.random.default_rng(20261122)
    boot = np.empty((B, T, K)); adj = np.empty((B, K))
    for b in range(B):
        wts = np.bincount(rng.integers(0, F, F), minlength=F)[fi].astype(float)
        for t in range(T):
            m = period == t; boot[b, t] = np.average(a[m], axis=0, weights=wts[m])
        sw = np.sqrt(wts); adj[b] = np.linalg.lstsq(Xc * sw[:, None], a * sw[:, None], rcond=None)[0][T - 1]
    means = np.array([a[period == t].mean(0) for t in range(T)])
    lo, hi = np.quantile(boot[:, -1] - boot[:, 0], [.025, .975], axis=0)
    ref = pd.read_csv(f"{V}/results/temporal_contrasts.csv"); ref = ref[ref.contrast == "first_to_last"].set_index("topic")
    report["S3_reproduces_archived_first_to_last_CI"] = bool(np.allclose(100 * lo, ref.loc[TOP, "lo_pp"], atol=1e-6) and np.allclose(100 * hi, ref.loc[TOP, "hi_pp"], atol=1e-6))
    rows = []
    for t in range(T - 1):
        d = boot[:, t + 1] - boot[:, t]; l, h = np.quantile(d, [.025, .975], axis=0)
        for ki, k in enumerate(TOP):
            rows.append(dict(topic=k, pair=f"{PL[t]}→{PL[t+1]}", change_pp=100 * (means[t + 1, ki] - means[t, ki]), lo_pp=100 * l[ki], hi_pp=100 * h[ki]))
    pd.DataFrame(rows).to_csv(f"{OUT}/S3_adjacent_contrasts.csv", index=False)
    def pval(d): return np.minimum(1, 2 * np.minimum((d <= 0).mean(0), (d >= 0).mean(0)))
    def holm(p):
        o = np.argsort(p); m = len(p); adjp = np.empty(m); run = 0
        for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adjp[i] = run
        return adjp
    def bh(p):
        o = np.argsort(p); m = len(p); q = np.empty(m); prev = 1
        for r in range(m - 1, -1, -1): i = o[r]; prev = min(prev, p[i] * m / (r + 1)); q[i] = prev
        return q
    pu = pval(boot[:, -1] - boot[:, 0]); pa = pval(adj)
    mult = pd.DataFrame(dict(topic=TOP, p_unadjusted_contrast=pu, holm_unadjusted=holm(pu), bh_unadjusted=bh(pu),
                             p_adjusted_contrast=pa, holm_adjusted=holm(pa), bh_adjusted=bh(pa)))
    mult.to_csv(f"{OUT}/S3_multiplicity.csv", index=False)

    
    sc = pd.read_csv(f"{V}/results/validation/completion_article_scores.csv")
    au = pd.read_csv(f"{V}/results/validation/test_similarity_audit.csv", usecols=["doc_id", "max_train_tfidf_cosine", "nearest_train_family_id", "family_id"])
    te = sc[(sc.split == "test") & sc.nonempty_halves.astype(str).str.lower().eq("true")].merge(au, on=["doc_id"], how="left", suffixes=("", "_a"))
    report["S4_test_articles"] = int(len(te)); report["S4_missing_similarity"] = int(te.max_train_tfidf_cosine.isna().sum())
    report["S4_similarity_quantiles"] = {q: round(float(te.max_train_tfidf_cosine.quantile(q)), 3) for q in (.1, .25, .5, .75, .9)}
    rows = []; rng = np.random.default_rng(20261124)
    for thr in [None, 0.98, 0.95, 0.90, 0.80]:
        d = te if thr is None else te[te.max_train_tfidf_cosine < thr]
        g = d.groupby(["treaty_id", "family_id"])[["DETM_nll", "LDA_nll"]].mean().reset_index()
        fams = g.family_id.unique(); diff = []
        for _ in range(B):
            pick = rng.choice(fams, len(fams)); gg = pd.concat([g[g.family_id == f] for f in pick])
            diff.append((gg.DETM_nll - gg.LDA_nll).mean())
        rows.append(dict(threshold="all" if thr is None else f"<{thr}", articles=len(d), instruments=g.treaty_id.nunique(), families=len(fams),
                         DETM=g.DETM_nll.mean(), LDA=g.LDA_nll.mean(), diff=(g.DETM_nll - g.LDA_nll).mean(),
                         lo=np.quantile(diff, .025), hi=np.quantile(diff, .975),
                         DETM_article=d.DETM_nll.mean(), LDA_article=d.LDA_nll.mean()))
    pd.DataFrame(rows).to_csv(f"{OUT}/S4_similarity_thresholds.csv", index=False)

    
    rows = []
    for tag in ["full_k16_s0_nmf", "full_k16_s1_nmf", "full_k16_s2_nmf", "full_k16_s0_random"]:
        f = f"{V}/model/runs/DETM_structured_{tag}_training.csv"
        if os.path.exists(f):
            d = pd.read_csv(f); d["run"] = tag; rows.append(d)
    conv = pd.concat(rows); conv.to_csv(f"{OUT}/S5_training_curves.csv", index=False)
    last = conv.groupby("run").tail(1)[["run", "epoch", "loss", "nll", "kl_theta", "kl_alpha", "kl_eta", "elapsed_seconds"]]
    last.to_csv(f"{OUT}/S5_final_elbo_components.csv", index=False)
    d0 = conv[conv.run == "full_k16_s0_nmf"].set_index("epoch").loss
    report["S5_loss_change_last50_pct"] = round(100 * (d0.loc[100] - d0.loc[150]) / d0.loc[100], 3)

    
    src = art.groupby("treaty_id").source_origin.first()
    tri = tr.set_index("treaty_id")
    rows = []
    for name, mask in {"all": slice(None), **{f"source={s}": (src == s) for s in src.unique()}}.items():
        sub = inst if name == "all" else inst[mask.loc[inst.index]]
        pp = tri.period.loc[sub.index]
        for t in range(T):
            m = pp == t
            for k in FOCUS: rows.append(dict(stratum=name, period=PL[t], topic=k, instruments=int(m.sum()), share_pct=100 * sub.loc[m, k].mean() if m.any() else np.nan))
    pd.DataFrame(rows).to_csv(f"{OUT}/S6_source_strata.csv", index=False)
    yr = tri.year.loc[inst.index].astype(int)
    rows = []
    for width in (4, 5, 6):
        for offset in range(width):
            edges = list(range(1995 - width + offset, 2027, width))
            lab = pd.cut(yr, bins=[e - 0.5 for e in edges], right=False)
            g = inst.groupby(lab, observed=True).mean(); n = inst.groupby(lab, observed=True).size()
            g = g[n >= 15]
            for k in ["T03", "T08", "T06", "T12"]:
                dd = g[k].diff().iloc[1:]
                j = dd.abs().idxmax() if k != "T12" else dd.idxmax()
                pos = list(g.index).index(j)
                rows.append(dict(width=width, offset=offset, topic=k, largest_change_between=f"{g.index[pos-1]}→{j}", change_pp=100 * dd.loc[j]))
    pd.DataFrame(rows).to_csv(f"{OUT}/S6_alternative_bins.csv", index=False)
    json.dump(report, open(f"{OUT}/phase1_report.json", "w"), indent=2, default=str)
    print(json.dumps(report, indent=1, default=str))

def _term_allocation():
    import sys, json, numpy as np, pandas as pd
    from scipy import sparse
    V = sys.argv[1]; OUT = sys.argv[2]
    TOP = [f"T{k:02d}" for k in range(1, 17)]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    meta = pd.read_csv(f"{V}/data/metadata.csv", usecols=["doc_id", "period"]); meta["doc_id"] = meta.doc_id.astype(str)
    z = np.load(f"{V}/model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz", allow_pickle=False)
    fit = z["fit_mask"].astype(bool); ids = z["doc_ids"].astype(str)[fit]; th = z["theta"][fit]
    per = meta.set_index("doc_id").period.loc[ids].to_numpy(int)
    C = np.load(f"{V}/data/counts_joint_full.npz", allow_pickle=False)
    X = sparse.csr_matrix((C["data"], C["indices"], C["indptr"]), shape=tuple(C["shape"]))
    vocab = json.load(open(f"{V}/data/vocabulary_joint_full.json"))
    row = {d: i for i, d in enumerate(meta.doc_id)}; Xf = X[[row[d] for d in ids]]
    rows = []
    for w in ["safeguard", "customs_duties", "equivalent"]:
        col = np.asarray(Xf[:, vocab.index(w)].todense()).ravel()
        for t in range(6):
            m = per == t; a = (th[m] * col[m][:, None]).sum(0); a = 100 * a / a.sum(); o = np.argsort(-a)
            rows.append(dict(word=w, period=PL[t], occurrences=int(col[m].sum()),
                             **{f"top{j+1}": f"{TOP[o[j]]} {a[o[j]]:.0f}%" for j in range(3)},
                             T03=round(float(a[2]), 1), T08=round(float(a[7]), 1)))
    pd.DataFrame(rows).to_csv(f"{OUT}/S2_term_allocation_across_topics.csv", index=False)

def _k_robustness():
    import sys, json
    import numpy as np, pandas as pd

    ROOT, OUT = sys.argv[1], sys.argv[2]
    V = str(ROOT)
    meta = pd.read_csv(f"{V}/data/metadata.csv", usecols=["doc_id", "treaty_id"])
    tid = dict(zip(meta.doc_id.astype(str), meta.treaty_id.astype(str)))

    def load(k):
        z = np.load(f"{V}/model/runs/DETM_structured_full_k{k}_s0_nmf_outputs.npz", allow_pickle=False)
        fit = z["fit_mask"].astype(bool)
        t = pd.DataFrame(np.asarray(z["theta"][fit], dtype=np.float64))
        t["treaty_id"] = [tid[d] for d in z["doc_ids"][fit].astype(str)]
        t["period"] = z["period_index"][fit]
        shares = t.groupby(["period", "treaty_id"]).mean().groupby("period").mean().to_numpy() * 100
        return z["beta"].mean(0), shares

    def cos(a, b):
        a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True)
        return a @ b.T

    b16, s16 = load(16)
    ref = pd.read_csv(f"{V}/results/joint_prevalence.csv")
    ref = ref.assign(p=ref["mean"] * 100).pivot(index="period", columns="topic", values="p").to_numpy()
    assert np.allclose(ref, s16, atol=1e-6), "K=16 shares do not reproduce joint_prevalence.csv"
    print("check: K=16 shares reproduce joint_prevalence.csv")

    rows = []
    d16 = s16[5] - s16[0]
    for k in (8, 24):
        bk, sk = load(k)
        S = cos(b16, bk)
        best_alt = S.argmax(1)
        best_primary = S.argmax(0)
        dk = sk[5] - sk[0]
        for t in range(16):
            j = best_alt[t]
            group = [c for c in range(k) if best_primary[c] == t]
            rows.append(dict(K=k, topic=f"T{t+1:02d}", primary_change=round(d16[t], 2), best_component=j + 1,
                             best_cosine=round(S[t, j], 3), best_component_change=round(dk[j], 2),
                             best_is_mutual=bool(best_primary[j] == t),
                             group_components=" ".join(str(c + 1) for c in group),
                             group_change=round(sum(dk[c] for c in group), 2) if group else None,
                             same_direction_best=bool(np.sign(dk[j]) == np.sign(d16[t]))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))

def _phase2():
    import sys, json
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy import sparse
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics.pairwise import cosine_similarity

    ROOT = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
    from detm import npmi

    RR = ROOT / "model/runs_revision"
    TOP = [f"T{k:02d}" for k in range(1, 17)]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    FOCUS = ["T03", "T08", "T06", "T12", "T15", "T02", "T09", "T04", "T11"]
    WORDS = {"T03": ["safeguard", "customs_duties", "equivalent"], "T16": ["intellectual_property", "judicial"],
             "T06": ["digital", "agricultural"]}
    B, SEED = 2000, 20261122
    b01 = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()

    meta = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False,
                       usecols=["doc_id", "treaty_id", "family_id", "period", "eligible_primary", "is_continuity", "is_accession"])
    meta["doc_id"] = meta.doc_id.astype(str)
    elig = b01(meta.eligible_primary); period = meta.period.to_numpy(int)
    ca_doc = b01(meta.is_continuity) | b01(meta.is_accession)
    tr = pd.read_csv(ROOT / "results/joint_treaty_topics.csv")
    for c in ["is_continuity", "is_accession", "us_party", "eu_party", "efta_party", "uk_party"]:
        tr[c] = b01(tr[c]).astype(float)
    tr = tr.set_index("treaty_id")
    X = sparse.load_npz(ROOT / "data/counts_joint_full.npz").astype(np.float64).tocsr()
    vocab = json.load(open(ROOT / "data/vocabulary_joint_full.json"))
    XL = sparse.load_npz(ROOT / "data/counts_joint_light_boilerplate.npz").astype(np.float64).tocsr()
    vocabL = json.load(open(ROOT / "data/vocabulary_joint_light_boilerplate.json"))

    P = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz")
    fitP = P["fit_mask"].astype(bool)
    assert np.array_equal(P["doc_ids"].astype(str), meta.doc_id.to_numpy(str))
    betaP = P["beta"].mean(0)

    def inst_table(theta, rows, cols):
        t = pd.DataFrame(np.asarray(theta[rows], float), columns=cols)
        t["treaty_id"] = meta.treaty_id.to_numpy()[rows]
        return t.groupby("treaty_id").mean()

    def contrasts(inst, cols):
        j = tr.loc[inst.index]
        per = j.period.to_numpy(int); fam, fi = np.unique(j.family_id.astype(str), return_inverse=True)
        a = inst[cols].to_numpy()
        Xc = np.column_stack([np.ones(len(j)), *[per == t for t in range(1, 6)], np.log(j.tokens.to_numpy(float)),
                              j[["us_party", "eu_party", "efta_party", "uk_party", "is_continuity", "is_accession"]].to_numpy(float)])
        keep = Xc.std(0) > 0; keep[0] = True; Xc = Xc[:, keep]
        last = int(keep[:6].sum()) - 1
        rng = np.random.default_rng(SEED); d = np.empty((B, len(cols))); adj = np.empty((B, len(cols)))
        for b in range(B):
            w = np.bincount(rng.integers(0, len(fam), len(fam)), minlength=len(fam))[fi].astype(float)
            d[b] = np.average(a[per == 5], 0, w[per == 5]) - np.average(a[per == 0], 0, w[per == 0])
            sw = np.sqrt(w); adj[b] = np.linalg.lstsq(Xc * sw[:, None], a * sw[:, None], rcond=None)[0][last]
        pt = a[per == 5].mean(0) - a[per == 0].mean(0)
        pa = np.linalg.lstsq(Xc, a, rcond=None)[0][last]
        means = np.array([a[per == t].mean(0) for t in range(6)])
        res = {}
        for i, c in enumerate(cols):
            res[c] = dict(first=100 * means[0, i], last=100 * means[5, i], change=100 * pt[i],
                          lo=100 * np.quantile(d[:, i], .025), hi=100 * np.quantile(d[:, i], .975),
                          adj=100 * pa[i], adj_lo=100 * np.quantile(adj[:, i], .025), adj_hi=100 * np.quantile(adj[:, i], .975),
                          **{f"p{t}": 100 * means[t, i] for t in range(6)})
        return res

    def align(beta_run, voc_run):
        if voc_run is vocab:
            b = beta_run
        else:
            idx = {w: i for i, w in enumerate(voc_run)}
            common = [i for i, w in enumerate(vocab) if w in idx]
            bp = betaP[:, common]; b = beta_run[:, [idx[vocab[i]] for i in common]]
            sim = cosine_similarity(bp, b); r, c = linear_sum_assignment(-sim)
            return {TOP[i]: (int(j), float(sim[i, j])) for i, j in zip(r, c)}, sim
        sim = cosine_similarity(betaP, b); r, c = linear_sum_assignment(-sim)
        return {TOP[i]: (int(j), float(sim[i, j])) for i, j in zip(r, c)}, sim

    
    primary_inst = inst_table(P["theta"], fitP, TOP)
    ref = contrasts(primary_inst, FOCUS)
    assert abs(ref["T03"]["first"] - 12.11) < .01 and abs(ref["T03"]["last"] - 2.23) < .01, ref["T03"]
    cohP, divP, _ = npmi(betaP, X[fitP])

    rows_q, rows_c, rows_l, rows_match = [], [], [], []
    rows_q.append(dict(run="Primary DETM (K = 16, seed 0)", tag="primary", k=16, npmi=cohP, diversity=divP,
                       mean_match_cos=1.0, matched_ge80=16))
    for f in ["T03", "T08", "T06", "T12", "T15", "T02", "T09", "T04", "T11"]:
        rows_c.append(dict(run="primary", topic=f, match=f, cos=1.0, **ref[f]))

    LABEL = {"static": "Static ETM (single period)", "tied": "DETM, time-invariant topic embeddings",
             "exclude_ca": "DETM refit excl. continuity and accession", "light": "DETM, boilerplate-retaining vocabulary"}
    for mf in sorted(RR.glob("REV_*_full_*_metadata.json")):
        m = json.loads(mf.read_text())
        if m["status"] != "complete":
            continue
        tag = m["tag"]; z = np.load(RR / f"{tag}_outputs.npz")
        assert np.array_equal(z["doc_ids"].astype(str), meta.doc_id.to_numpy(str))
        fit = z["fit_mask"].astype(bool); K = m["k"]
        voc = vocabL if m["variant"] == "light" else vocab; XX = XL if m["variant"] == "light" else X
        beta_avg = z["beta"].mean(0)
        coh, div, _ = npmi(beta_avg, XX[fit])
        al, S = align(beta_avg, voc)
        if m["variant"] == "standard":
            name = f"DETM K = {K}" if K != 16 else f"DETM δ = {m['delta']:g}"
        else:
            name = LABEL[m["variant"]]
        cos = np.array([v[1] for v in al.values()])
        mass = z["theta"][fit].mean(0); eff = float(np.exp(-(mass * np.log(mass + 1e-12)).sum()))
        rows_q.append(dict(run=name, tag=tag, k=K, npmi=coh, diversity=div, effective_topics=eff, mean_match_cos=cos.mean(),
                           matched_ge80=int((cos >= .8).sum())))
        for t, (j, c) in al.items():
            rows_match.append(dict(run=name, topic=t, native=j + 1, cos=c))
        cols = [f"N{j+1:02d}" for j in range(K)]
        inst = inst_table(z["theta"], fit & elig, cols)
        focus = [t for t in FOCUS if t in al]
        res = contrasts(inst, [f"N{al[t][0]+1:02d}" for t in focus])
        for t in focus:
            n = f"N{al[t][0]+1:02d}"
            rows_c.append(dict(run=name, topic=t, match=n, cos=al[t][1], **res[n]))
        
        for t in focus:
            i = TOP.index(t)
            grp = [j for j in range(K) if S[:, j].argmax() == i and S[i, j] >= .5]
            if len(grp) > 1:
                inst2 = inst.copy(); inst2["MERGED"] = inst2[[f"N{j+1:02d}" for j in grp]].sum(1)
                r2 = contrasts(inst2, ["MERGED"] + [f"N{j+1:02d}" for j in grp])
                rows_c.append(dict(run=name, topic=t, match="+".join(f"N{j+1:02d}" for j in grp),
                                   cos=float(cosine_similarity(betaP[i:i+1], beta_avg[grp].sum(0, keepdims=True))[0, 0]) if voc is vocab else np.nan,
                                   **r2["MERGED"]))
                for j in grp:
                    n = f"N{j+1:02d}"
                    rows_c.append(dict(run=name, topic=t + " part", match=n, cos=float(S[i, j]), **r2[n]))
        for t, ws in WORDS.items():
            if t not in al:
                continue
            j = al[t][0]
            for w in ws:
                if w not in voc:
                    continue
                vi = voc.index(w)
                for p in range(z["beta"].shape[0]):
                    rows_l.append(dict(run=name, topic=t, word=w, period=PL[p] if z["beta"].shape[0] == 6 else "all",
                                       beta_pct=100 * float(z["beta"][p, j, vi]), cos=al[t][1]))

    pd.DataFrame(rows_q).to_csv(OUT / "R_quality_alignment.csv", index=False)
    pd.DataFrame(rows_c).to_csv(OUT / "R_contrasts.csv", index=False)
    pd.DataFrame(rows_l).to_csv(OUT / "R_lexical.csv", index=False)
    pd.DataFrame(rows_match).to_csv(OUT / "R_topic_matches.csv", index=False)

    
    arch = pd.read_csv(ROOT / "results/validation/completion_article_scores.csv")
    arch = arch[(arch.split == "test") & b01(arch.eligible_benchmark) & b01(arch.nonempty_halves)]
    comp = arch[["doc_id", "treaty_id", "family_id", "near_duplicate", "DETM_nll", "LDA_nll"]].copy()
    comp["doc_id"] = comp.doc_id.astype(str)
    sim = pd.read_csv(ROOT / "results/validation/test_similarity_audit.csv", usecols=["doc_id", "max_train_tfidf_cosine"])
    sim["doc_id"] = sim.doc_id.astype(str)
    comp = comp.merge(sim, on="doc_id", how="left", validate="one_to_one")
    assert comp.max_train_tfidf_cosine.notna().all()
    for mf in sorted(RR.glob("REV_*_benchmark_*_metadata.json")):
        m = json.loads(mf.read_text())
        if m["status"] != "complete":
            continue
        c = pd.read_csv(RR / f"{m['tag']}_completion.csv")[["doc_id", "completion_nll"]]
        c["doc_id"] = c.doc_id.astype(str)
        comp = comp.merge(c.rename(columns={"completion_nll": m["variant"] + "_nll"}), on="doc_id", how="left")
    models = [c for c in comp.columns if c.endswith("_nll")]
    out = []
    for cohort, sub in [("all", comp)] + [(f"<{t:g}", comp[comp.max_train_tfidf_cosine < t]) for t in (.98, .95, .90, .80)]:
        t = sub.groupby(["treaty_id", "family_id"])[models].mean().reset_index()
        fam, fi = np.unique(t.family_id, return_inverse=True)
        rng = np.random.default_rng(SEED); W = np.stack([np.bincount(rng.integers(0, len(fam), len(fam)), minlength=len(fam))[fi] for _ in range(B)])
        for mdl in models:
            r = dict(cohort=cohort, model=mdl[:-4], articles=len(sub), treaties=len(t), families=len(fam), treaty_macro=t[mdl].mean(),
                     article_macro=sub[mdl].mean())
            for refm in ["DETM", "LDA"]:
                if mdl[:-4] == refm:
                    continue
                dd = (t[mdl] - t[refm + "_nll"]).to_numpy(); bs = (W * dd).sum(1) / W.sum(1)
                r[f"diff_vs_{refm}"] = dd.mean(); r[f"lo_vs_{refm}"] = np.quantile(bs, .025); r[f"hi_vs_{refm}"] = np.quantile(bs, .975)
            out.append(r)
    pd.DataFrame(out).to_csv(OUT / "R_completion.csv", index=False)
    print(pd.DataFrame(rows_q).round(3).to_string())
    print(pd.DataFrame(out).round(3).to_string())

def _phase3():
    import sys, json, re
    from pathlib import Path
    import numpy as np, pandas as pd
    import openpyxl

    ROOT, V1, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
    TOP = [f"T{k:02d}" for k in range(1, 17)]
    CORE = ["T03", "T08", "T06", "T12", "T15"]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    B, SEED = 2000, 20261122
    b01 = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    rep = {}

    tr = pd.read_csv(ROOT / "results/joint_treaty_topics.csv")
    for c in ["is_continuity", "is_accession", "us_party", "eu_party", "efta_party", "uk_party"]:
        tr[c] = b01(tr[c]).astype(float)
    per = tr.period.to_numpy(int)
    fam, fi = np.unique(tr.family_id.astype(str), return_inverse=True)
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, len(fam), len(fam)), minlength=len(fam))[fi] for _ in range(B)]).astype(float)
    Y = tr[TOP].to_numpy(float)
    assert np.allclose(Y.sum(1), 1, atol=1e-5)

    def design(variant="primary"):
        cols = [np.ones(len(tr))] + [(per == t).astype(float) for t in range(1, 6)] + [np.log(tr.tokens.to_numpy(float))]
        names = ["const"] + [f"P{t}" for t in range(1, 6)] + ["log_tokens"]
        parties = ["us_party", "eu_party", "efta_party", "uk_party"]
        if variant == "drop_uk":
            parties = ["us_party", "eu_party", "efta_party"]
        for p in parties:
            cols.append(tr[p].to_numpy(float)); names.append(p)
        if variant == "uk_split":
            cols[-1] = (tr.uk_party.to_numpy() * (1 - tr.is_continuity.to_numpy())); names[-1] = "uk_noncontinuity"
            cols.append(tr.uk_party.to_numpy() * tr.is_continuity.to_numpy()); names.append("uk_continuity")
        else:
            cols.append(tr.is_continuity.to_numpy(float)); names.append("is_continuity")
        cols.append(tr.is_accession.to_numpy(float)); names.append("is_accession")
        return np.column_stack(cols), names

    def ols_contrast(X, y, w=None):
        w = np.ones(len(y)) if w is None else w; sw = np.sqrt(w)
        return np.linalg.lstsq(X * sw[:, None], y * sw[:, None] if y.ndim > 1 else y * sw, rcond=None)[0]

    def fraclogit(X, y, w, iters=100):
        act = w > 0
        keep = np.array([j == 0 or X[act, j].std() > 0 for j in range(X.shape[1])])
        Xk = X[:, keep]; b = np.zeros(Xk.shape[1]); ybar = np.average(y, weights=w); b[0] = np.log(ybar / (1 - ybar))
        for _ in range(iters):
            eta = np.clip(Xk @ b, -30, 30); mu = 1 / (1 + np.exp(-eta)); v = np.maximum(mu * (1 - mu), 1e-10)
            z = eta + (y - mu) / v; ww = w * v
            nb = np.linalg.lstsq(Xk * np.sqrt(ww)[:, None], z * np.sqrt(ww), rcond=None)[0]
            if np.max(np.abs(nb - b)) < 1e-9:
                b = nb; break
            b = nb
        full = np.zeros(X.shape[1]); full[keep] = b
        return full

    def ame_last(X, b, w):
        X1 = X.copy(); X1[:, 1:6] = 0; X1[:, 5] = 1
        X0 = X.copy(); X0[:, 1:6] = 0
        p1 = 1 / (1 + np.exp(-X1 @ b)); p0 = 1 / (1 + np.exp(-X0 @ b))
        return np.average(p1 - p0, weights=w)

    
    X, names = design()
    lnY = np.log(Y); clr = lnY - lnY.mean(1, keepdims=True)
    rows = []
    for k in TOP:
        i = TOP.index(k); y = Y[:, i]
        ols = ols_contrast(X, y)[5]
        fl = ame_last(X, fraclogit(X, y, np.ones(len(y))), np.ones(len(y)))
        cl = ols_contrast(X, clr[:, i])[5]
        bo, bf, bc = np.empty(B), np.empty(B), np.empty(B)
        for r in range(B):
            w = W[r]
            bo[r] = ols_contrast(X, y, w)[5]
            bf[r] = ame_last(X, fraclogit(X, y, w), w)
            bc[r] = ols_contrast(X, clr[:, i], w)[5]
        q = lambda a: np.quantile(a, [.025, .975])
        rows.append(dict(topic=k, ols=100 * ols, ols_lo=100 * q(bo)[0], ols_hi=100 * q(bo)[1],
                         fraclogit_ame=100 * fl, fl_lo=100 * q(bf)[0], fl_hi=100 * q(bf)[1],
                         clr=cl, clr_lo=q(bc)[0], clr_hi=q(bc)[1]))
    p1 = pd.DataFrame(rows); p1.to_csv(OUT / "P1_functional_form.csv", index=False)
    ref = pd.read_csv(ROOT / "results/temporal_contrasts.csv")
    ref = ref[ref.contrast == "first_to_last"].set_index("topic")
    rep["P1_ols_matches_archive"] = bool(np.allclose(p1.set_index("topic").ols, ref.loc[TOP, "adjusted_pp"], atol=1e-6) and
                                         np.allclose(p1.set_index("topic").ols_lo, ref.loc[TOP, "adjusted_lo_pp"], atol=1e-6))

    
    vif = {}
    Xn = X[:, 1:]
    for j, n in enumerate(names[1:]):
        others = np.column_stack([np.ones(len(Xn)), np.delete(Xn, j, axis=1)])
        beta = np.linalg.lstsq(others, Xn[:, j], rcond=None)[0]
        resid = Xn[:, j] - others @ beta
        r2 = 1 - resid.var() / Xn[:, j].var()
        vif[n] = float(1 / (1 - r2)) if r2 < 1 else float("inf")
    rep["P1_VIF"] = {k: round(v, 2) for k, v in vif.items()}
    rep["P1_corr_uk_continuity"] = round(float(np.corrcoef(tr.uk_party, tr.is_continuity)[0, 1]), 3)
    rows = []
    for variant in ["primary", "drop_uk", "uk_split"]:
        Xv, nv = design(variant)
        est = ols_contrast(Xv, Y)[5]
        bs = np.stack([ols_contrast(Xv, Y, W[r])[5] for r in range(B)])
        lo, hi = np.quantile(bs, [.025, .975], axis=0)
        for i, k in enumerate(TOP):
            rows.append(dict(variant=variant, topic=k, adj=100 * est[i], lo=100 * lo[i], hi=100 * hi[i]))
    pd.DataFrame(rows).to_csv(OUT / "P1_uk_variants.csv", index=False)

    
    Yr = np.delete(Y, TOP.index("T05"), axis=1); Yr = Yr / Yr.sum(1, keepdims=True); TR = [t for t in TOP if t != "T05"]
    rows = []
    m0, m5 = Yr[per == 0].mean(0), Yr[per == 5].mean(0)
    bs = np.stack([np.average(Yr[per == 5], 0, W[r][per == 5]) - np.average(Yr[per == 0], 0, W[r][per == 0]) for r in range(B)])
    lo, hi = np.quantile(bs, [.025, .975], axis=0)
    for i, k in enumerate(TR):
        rows.append(dict(topic=k, first=100 * m0[i], last=100 * m5[i], change=100 * (m5[i] - m0[i]), lo=100 * lo[i], hi=100 * hi[i]))
    pd.DataFrame(rows).to_csv(OUT / "P2_renormalized_without_T05.csv", index=False)
    rep["P2_T05_share_by_period"] = [round(100 * float(Y[per == t, TOP.index("T05")].mean()), 2) for t in range(6)]

    
    cp = pd.read_csv(ROOT / "model/checkpoint_prevalence_changes.csv")
    cp = cp[cp.tag == "DETM_structured_full_k16_s0_nmf"].copy(); cp["topicT"] = cp.topic.map(lambda t: f"T{int(t):02d}")
    mx = cp.loc[cp.absolute_change_percentage_points.idxmax()]
    rep["P3_max"] = dict(topic=mx.topicT, period=PL[int(mx.period)], change=round(float(mx.change_percentage_points), 2),
                         checkpoint=round(100 * float(mx.checkpoint_prevalence), 2), final=round(100 * float(mx.final_prevalence), 2))
    rep["P3_mean_abs"] = round(float(cp.absolute_change_percentage_points.mean()), 3)
    core = cp[cp.topicT.isin(CORE)]
    rep["P3_core_max_abs_by_topic"] = core.groupby("topicT").absolute_change_percentage_points.max().round(2).to_dict()
    rep["P3_top5"] = cp.sort_values("absolute_change_percentage_points", ascending=False).head(5)[["topicT", "period", "change_percentage_points"]].round(2).values.tolist()
    
    piv = cp.pivot_table(index="topicT", columns="period", values=["checkpoint_prevalence", "final_prevalence"])
    rep["P3_core_first_to_last_epoch100_vs_150"] = {k: [round(100 * float(piv.loc[k, ("checkpoint_prevalence", 5)] - piv.loc[k, ("checkpoint_prevalence", 0)]), 2),
                                                         round(100 * float(piv.loc[k, ("final_prevalence", 5)] - piv.loc[k, ("final_prevalence", 0)]), 2)] for k in CORE}

    
    meta = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False,
                       usecols=["doc_id", "treaty_id", "period", "eligible_primary", "source", "source_origin",
                                "normalized_tokens_pre_vocabulary", "model_tokens", "tokens_joint_full", "raw_words"])
    meta["doc_id"] = meta.doc_id.astype(str); el = b01(meta.eligible_primary)
    terms = ["shall", "may", "must", "should", "not", "endeavour|endeavor"]
    hits = {t: {} for t in terms}
    with open(ROOT / "data/articles_all.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            tx = (d.get("text") or "").lower()
            for t in terms:
                hits[t][str(d["doc_id"])] = bool(re.search(r"\b(" + t + r")\b", tx))
    rows = []
    em = meta[el]
    for t in terms:
        h = em.doc_id.map(hits[t]).fillna(False).astype(bool).to_numpy()
        r = dict(term=t, all=100 * h.mean())
        for p in range(6):
            r[PL[p]] = 100 * h[em.period.to_numpy(int) == p].mean()
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "P4_modal_document_frequency.csv", index=False)
    vocab = json.load(open(ROOT / "data/vocabulary_joint_full.json"))
    rep["P4_in_vocabulary"] = {t: (t in vocab) for t in ["shall", "may", "must", "should", "not", "endeavour", "endeavor", "endeavours"]}
    nm = json.load(open(ROOT / "data/normalization_summary.json"))
    rep["P4_normalization_summary_keys"] = list(nm.keys())[:30]

    
    def regime(row):
        s = str(row.source)
        if row.source_origin == "ToTA_structured_XML":
            return "Structured XML (ToTA)"
        if row.source_origin == "held_maintext_PDFs":
            return "Native PDF, audited case texts"
        if any(s.startswith(x) for x in ["20171214", "20180517", "20190827", "20230608"]):
            return "Scanned PDF, OCR-recovered"
        if s.startswith("20230831"):
            return "Native PDF, geometry-recovered"
        return "Native PDF text layer (WTO collection)"
    em = meta[el].copy(); em["regime"] = em.apply(regime, axis=1)
    em["retained"] = em.model_tokens / em.normalized_tokens_pre_vocabulary.replace(0, np.nan)
    g = em.groupby("regime").agg(instruments=("treaty_id", "nunique"), articles=("doc_id", "size"),
                                 mean_raw_words=("raw_words", "mean"), median_raw_words=("raw_words", "median"),
                                 mean_model_tokens=("model_tokens", "mean"),
                                 token_retention_pct=("retained", lambda x: 100 * np.nanmean(x)))
    g["pooled_retention_pct"] = em.groupby("regime").apply(lambda d: 100 * d.model_tokens.sum() / d.normalized_tokens_pre_vocabulary.sum())
    g.reset_index().to_csv(OUT / "P5_regime_audit.csv", index=False)
    
    o = em[em.period == 4].groupby("regime").agg(articles=("doc_id", "size"), mean_raw_words=("raw_words", "mean"),
                                                 pooled_retention=("model_tokens", "sum"), pre=("normalized_tokens_pre_vocabulary", "sum"))
    o["pooled_retention_pct"] = 100 * o.pooled_retention / o.pre
    o.drop(columns=["pooled_retention", "pre"]).reset_index().to_csv(OUT / "P5_regime_audit_2015_19.csv", index=False)

    
    z = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz")
    ids = z["doc_ids"].astype(str); th = z["theta"]; idx = {d: i for i, d in enumerate(ids)}
    cases = [("RCEP", "held_rcep_2020_case_rcep_12_12.15", "Art. 12.15"), ("USMCA", "held_usmca_2018_case_usmca_19_19.11", "Art. 19.11"),
             ("CPTPP", "held_cptpp_2018_case_cptpp_14_14.11", "Art. 14.11"),
             ("RCEP", "held_rcep_2020_case_rcep_12_12.17", "Art. 12.17"), ("CPTPP", "held_cptpp_2018_case_cptpp_14_14.18", "Art. 14.18"),
             ("EU–Japan EPA", "held_eu_japan_2018_case_eu_japan_epa_8_8.63", "Art. 8.63"),
             ("EU–Japan EPA", "held_eu_japan_2018_case_eu_japan_epa_8_8.81", "Art. 8.81")]
    rows = []
    for agr, d, art in cases:
        v = th[idx[d]]; o = np.argsort(-v)[:4]
        rows.append(dict(agreement=agr, article=art, doc_id=d, eligible=bool(el[meta.doc_id.to_numpy() == d][0]),
                         **{f"top{j+1}": f"{TOP[o[j]]} {100*v[o[j]]:.1f}" for j in range(4)},
                         T07=100 * v[TOP.index("T07")], T08=100 * v[TOP.index("T08")], T12=100 * v[TOP.index("T12")]))
    pd.DataFrame(rows).to_csv(OUT / "P6_case_provisions.csv", index=False)

    
    KW = ["digital", "electronic_commerce", "e_commerce", "environment", "environmental", "labour", "labor", "workers",
          "state_owned_enterprises", "enterprises", "data", "climate", "sustainable_development", "gender", "small", "medium"]
    KW = [w for w in KW if w in vocab]
    rep["P7_keywords_in_vocab"] = KW
    rows = []
    inst_meta = meta[el][["doc_id", "treaty_id"]]
    for tag, K in [("DETM_structured_full_k16_s0_nmf", 16), ("DETM_structured_full_k24_s0_nmf", 24)]:
        zz = np.load(ROOT / f"model/runs/{tag}_outputs.npz"); bavg = zz["beta"].mean(0)
        fit = zz["fit_mask"].astype(bool)
        t = pd.DataFrame(zz["theta"][fit], columns=range(K)); t["treaty_id"] = meta.treaty_id.to_numpy()[fit]
        inst = t.groupby("treaty_id").mean(); pp = tr.set_index("treaty_id").loc[inst.index].period.to_numpy(int)
        for w in KW:
            v = vocab.index(w); j = int(bavg[:, v].argmax())
            top = [vocab[x] for x in np.argsort(-bavg[j])[:8]]
            rank = int((bavg[j] > bavg[j, v]).sum()) + 1
            rows.append(dict(model=f"K = {K}", word=w, component=j + 1, rank_in_component=rank, top_words=", ".join(top),
                             first=100 * inst[j][pp == 0].mean(), last=100 * inst[j][pp == 5].mean()))
    for tag, K in [("REV_standard_full_k20_s0_d0.005", 20)]:
        zz = np.load(ROOT / f"model/runs_revision/{tag}_outputs.npz"); bavg = zz["beta"].mean(0)
        fit = zz["fit_mask"].astype(bool) & el
        t = pd.DataFrame(zz["theta"][fit], columns=range(K)); t["treaty_id"] = meta.treaty_id.to_numpy()[fit]
        inst = t.groupby("treaty_id").mean(); pp = tr.set_index("treaty_id").loc[inst.index].period.to_numpy(int)
        for w in KW:
            v = vocab.index(w); j = int(bavg[:, v].argmax())
            top = [vocab[x] for x in np.argsort(-bavg[j])[:8]]
            rank = int((bavg[j] > bavg[j, v]).sum()) + 1
            rows.append(dict(model=f"K = {K}", word=w, component=j + 1, rank_in_component=rank, top_words=", ".join(top),
                             first=100 * inst[j][pp == 0].mean(), last=100 * inst[j][pp == 5].mean()))
    pd.DataFrame(rows).to_csv(OUT / "P7_new_issues.csv", index=False)
    
    Xc = None
    from scipy import sparse
    C = np.load(ROOT / "data/counts_joint_full.npz"); Xc = sparse.csr_matrix((C["data"], C["indices"], C["indptr"]), shape=tuple(C["shape"]))
    Xe = Xc[np.flatnonzero(el)]; pe = meta.period.to_numpy(int)[el]
    rows = []
    for w in KW:
        col = np.asarray((Xe[:, vocab.index(w)] > 0).todense()).ravel()
        rows.append(dict(word=w, **{PL[p]: 100 * col[pe == p].mean() for p in range(6)}))
    pd.DataFrame(rows).to_csv(OUT / "P7_new_issue_docfreq.csv", index=False)

    
    key = pd.DataFrame(list(openpyxl.load_workbook(V1 / "eval/AUTHORS_ONLY_answer_key.xlsx", data_only=True)["TaskB_key"].values))
    key.columns = key.iloc[0]; key = key.iloc[1:]
    unsure = {}
    for rater, f in [("A", V1 / "returned/Rater_A_Part1_TaskB_completed.xlsx"),
                     ("B", V1 / "returned/Rater_B_Part1_TaskB_completed.xlsx")]:
        ws = openpyxl.load_workbook(f, data_only=True).active
        for r in ws.iter_rows(min_row=8, values_only=True):
            if r[0] and str(r[0]).startswith("B") and str(r[0]) != "EXAMPLE":
                unsure[(rater, r[0])] = str(r[8]).strip().lower() in ("yes", "y", "unsure", "true", "1") if r[8] is not None else False
    rows = []
    for _, r in key.iterrows():
        rows.append(dict(item=r.item_id, topic=r.topic, intruder=r.intruder, intruder_topic=r.intruder_source_topic,
                         unsure_A=unsure.get(("A", r.item_id)), unsure_B=unsure.get(("B", r.item_id))))
    p8 = pd.DataFrame(rows); p8.to_csv(OUT / "P8_intrusion_unsure.csv", index=False)
    rep["P8_unsure_counts"] = {"A": int(p8.unsure_A.sum()), "B": int(p8.unsure_B.sum())}
    rep["P8_B_unsure_by_topic"] = p8[p8.unsure_B == True].groupby("topic").size().to_dict()
    json.dump(rep, open(OUT / "phase3_report.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))

def _phase4():
    import sys, re, json
    from pathlib import Path
    import numpy as np, pandas as pd
    ROOT, V1, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(exist_ok=True)
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    b01 = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    m = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False,
                    usecols=["doc_id", "treaty_id", "period", "article", "article_title", "eligible_primary"])
    m["doc_id"] = m.doc_id.astype(str)
    z = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz")
    assert (z["doc_ids"].astype(str) == m.doc_id.to_numpy()).all()
    TH = z["theta"]; el = b01(m.eligible_primary)
    
    CATS = [
        ("Investor–state arbitration", r"claim to arbitration|claim by an investor|submission of a claim|investor of|between investors|admissibility of claims|receipts under insurance|urgent energy|consent|governing law|consolidation|award|arbitral tribunal|investment disputes|interim measures of protection|claimant|respondent|notice of intent|service of documents|transparency of arbitral|non-disputing|amicus|place of arbitration|expenses|receivers"),
        ("Compliance and remedies", r"implementation|compliance|benefit suspension|reasonable period|compensation|suspension of (benefits|concessions|obligations)|temporary remedies|non-compliance|post suspension|retaliat"),
        ("Panel constitution", r"establishment|selection|composition|constitution of|list of (arbitrators|panel)|qualifications|panel of experts|terms of reference|appointment|roster|code of conduct|replacement"),
        ("Procedure and reports", r"rules of procedure|procedure|costs|time.?periods|time.?limits|third part|documents|notice|discontinuance|confidentiality|language|location|objection|proceedings|conduct of|expert|report|ruling|time limits|technical advice|functions|hearing|submissions|deliberation|decision|interpretation|preliminary|request|panel|tribunal|arbitrat|appeal|review"),
        ("Consultation and alternative methods", r"good offices|conciliation|mediation|consultation|amicable|further negotiation"),
        ("Scope, forum, and general", r"choice of for|dispute settlement|settlement of disputes|dispute resolution|general|application|scope|coverage|relation with|general provisions|definitions|objective|cooperation|contact point|other provisions|private rights|domestic"),
    ]
    def cat(t):
        t = str(t).lower()
        for n, p in CATS:
            if re.search(p, t):
                return n
        return "Other"
    e = m[el].copy(); e["t12"] = TH[el, 11]
    d = e[e.t12 >= .5].copy(); d["category"] = d.article_title.map(cat)
    tab = pd.crosstab(d.category, d.period).reindex(columns=range(6), fill_value=0)
    inst = e.groupby("period").treaty_id.nunique()
    rows = []
    for c in [n for n, _ in CATS] + ["Other"]:
        r = {"category": c}
        for p in range(6):
            r[f"{PL[p]} per instrument"] = tab.loc[c, p] / inst[p] if c in tab.index else 0
            r[f"{PL[p]} share"] = 100 * tab.loc[c, p] / tab[p].sum() if c in tab.index else 0
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "Q1_T12_categories.csv", index=False)
    tot = {PL[p]: [int(tab[p].sum()), round(tab[p].sum() / inst[p], 2)] for p in range(6)}
    ex = (d.sort_values("t12", ascending=False).groupby("category").head(3)
          [["category", "treaty_id", "period", "article", "article_title", "t12"]])
    ex.to_csv(OUT / "Q1_T12_examples.csv", index=False)
    
    C = pd.read_csv(V1 / "results_expert_eval/deidentified_ratings_taskC.csv")
    q = C[C.model_dominant.isin(["T01", "T05"])]
    rows3 = []
    for t, g in q.groupby("model_dominant"):
        rows3.append(dict(topic=t, n=len(g), A_agrees=int((g.rater_A_primary == t).sum()), B_agrees=int((g.rater_B_primary == t).sum()),
                          A_top=g.rater_A_primary.value_counts().head(4).to_dict(), B_top=g.rater_B_primary.value_counts().head(4).to_dict(),
                          raters_agree=int((g.rater_A_primary == g.rater_B_primary).sum())))
    q3 = pd.DataFrame(rows3).set_index("topic")
    q3.to_csv(OUT / "Q3_T01_T05_assignments.csv")
    json.dump({"Q1_T12_dominant_by_period": tot, "Q3": q3.astype(str).to_dict()}, open(OUT / "phase4_report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(tot)); print(pd.DataFrame(rows).round(2).to_string()); print(q3.to_string()); print(ex.to_string())

def _phase5():
    import sys, re, json
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy import sparse
    from scipy.stats import spearmanr
    ROOT, V1, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(exist_ok=True)
    TOP = [f"T{k:02d}" for k in range(1, 17)]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    rep = {}
    meta = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False,
                       usecols=["doc_id", "treaty_id", "period", "article_title", "eligible_primary"])
    meta["doc_id"] = meta.doc_id.astype(str)
    el = meta.eligible_primary.astype(str).str.lower().isin(["true", "1"]).to_numpy()
    z = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz")
    assert (z["doc_ids"].astype(str) == meta.doc_id.to_numpy()).all()
    TH = z["theta"]; BETA = z["beta"]
    text = {}
    with open(ROOT / "data/articles_all.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line); text[str(d["doc_id"])] = (d.get("text") or "")
    em = meta[el].copy(); idx = np.flatnonzero(el)
    em["text"] = em.doc_id.map(text).fillna("").str.lower()
    for k in ["T01", "T03", "T04", "T05", "T08"]:
        em[k] = TH[idx, TOP.index(k)]
    
    sg = em[em.text.str.contains(r"\bsafeguard")].copy()
    head = sg.article_title.fillna("").str.lower()
    sg["headed"] = head.str.contains("safeguard|emergency action|emergency measure|special measures")
    sg["wto_ref"] = sg.text.str.contains(r"article xix|agreement on safeguards|safeguards agreement")
    sg["procedural"] = sg.text.str.contains(r"investigat|provisional|serious injury|notif") & sg.text.str.contains(r"duration|extend|compensat|period of")
    def ptype(r):
        if r.headed and r.procedural:
            return "Dedicated safeguard article with procedural detail"
        if r.headed:
            return "Dedicated safeguard article, reference or general"
        if r.wto_ref:
            return "Other article citing GATT Article XIX or the Agreement on Safeguards"
        return "Other article mentioning safeguards"
    sg["ptype"] = sg.apply(ptype, axis=1)
    inst = em.groupby("period").treaty_id.nunique()
    rows = []
    for p in range(6):
        g = sg[sg.period == p]
        r = dict(period=PL[p], articles=len(g), per_instrument=len(g) / inst[p],
                 instruments_with_any=100 * g.treaty_id.nunique() / inst[p])
        for t in ["Dedicated safeguard article with procedural detail", "Dedicated safeguard article, reference or general",
                  "Other article citing GATT Article XIX or the Agreement on Safeguards", "Other article mentioning safeguards"]:
            r[t] = 100 * (g.ptype == t).mean() if len(g) else np.nan
        for k in ["T03", "T04", "T08"]:
            r["mean_" + k] = 100 * g[k].mean() if len(g) else np.nan
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "R1_safeguard_provisions.csv", index=False)
    bytype = sg.groupby("ptype")[["T03", "T04", "T08"]].mean().mul(100).round(1)
    bytype["n"] = sg.groupby("ptype").size()
    bytype.to_csv(OUT / "R1_safeguard_by_type.csv")
    dp = sg[sg.ptype == "Dedicated safeguard article with procedural detail"]
    dpt = dp.groupby("period").agg(n=("doc_id", "size"), T03=("T03", "mean"), T04=("T04", "mean"), T08=("T08", "mean"))
    dpt[["T03", "T04", "T08"]] *= 100; dpt["per_instrument"] = dpt.n / inst
    dpt.index = [PL[i] for i in dpt.index]; dpt.round(2).to_csv(OUT / "R1_dedicated_procedural_by_period.csv")
    
    vocab = json.load(open(ROOT / "data/vocabulary_joint_full.json")); v = vocab.index("safeguard")
    C = np.load(ROOT / "data/counts_joint_full.npz", allow_pickle=False)
    X = sparse.csr_matrix((C["data"], C["indices"], C["indptr"]), shape=tuple(C["shape"]))
    col = np.asarray(X[:, v].todense()).ravel()
    zs = np.load(ROOT / "model/runs_revision/REV_static_full_k16_s0_d0.005_outputs.npz")
    bs = zs["beta"][0]; bp = BETA.mean(0)
    from sklearn.metrics.pairwise import cosine_similarity
    from scipy.optimize import linear_sum_assignment
    S = cosine_similarity(bp, bs); r_, c_ = linear_sum_assignment(-S); match = dict(zip(r_, c_))
    j3 = match[2]; rep["R2_static_T03_component"] = int(j3) + 1; rep["R2_static_T03_cos"] = round(float(S[2, j3]), 3)
    rep["R2_static_safeguard_beta_pct"] = round(100 * float(bs[j3, v]), 2)
    rows = []
    per = meta.period.to_numpy(int)
    for p in range(6):
        m = el & (per == p) & (col > 0)
        a_dyn = (TH[m] * col[m][:, None]).sum(0); a_dyn /= a_dyn.sum()
        a_sta = (zs["theta"][m] * col[m][:, None]).sum(0); a_sta /= a_sta.sum()
        
        rd = TH[m] * BETA[p][:, v][None, :]; rd /= rd.sum(1, keepdims=True); rd = (rd * col[m][:, None]).sum(0); rd /= rd.sum()
        rs = zs["theta"][m] * bs[:, v][None, :]; rs /= rs.sum(1, keepdims=True); rs = (rs * col[m][:, None]).sum(0); rs /= rs.sum()
        rows.append(dict(period=PL[p], DETM_theta_T03=100 * a_dyn[2], static_theta_T03=100 * a_sta[j3],
                         DETM_resp_T03=100 * rd[2], static_resp_T03=100 * rs[j3],
                         DETM_beta_T03=100 * float(BETA[p, 2, v]), static_beta_T03=100 * float(bs[j3, v])))
    pd.DataFrame(rows).to_csv(OUT / "R2_static_vs_dynamic_safeguard.csv", index=False)
    
    rows = []
    for k in range(16):
        d = BETA[5, k] - BETA[0, k]
        up = np.argsort(-d)[:5]; dn = np.argsort(d)[:5]
        rows.append(dict(topic=TOP[k], largest_increases="; ".join(f"{vocab[i]} (+{100*d[i]:.2f})" for i in up),
                         largest_decreases="; ".join(f"{vocab[i]} ({100*d[i]:.2f})" for i in dn)))
    pd.DataFrame(rows).to_csv(OUT / "R3_largest_word_changes.csv", index=False)
    rep["R3_T03_rank_of_safeguard_increase"] = int((BETA[5, 2] - BETA[0, 2] > BETA[5, 2, v] - BETA[0, 2, v]).sum()) + 1
    
    rows = []
    for w in ["shall", "should", "may", "must"]:
        has = em.text.str.contains(r"\b" + w + r"\b").to_numpy()
        rate = em.text.str.count(r"\b" + w + r"\b") / np.maximum(em.text.str.split().str.len(), 1) * 1000
        r = dict(term=w, pct_articles=100 * has.mean())
        for k in ["T01", "T05"]:
            r[f"mean_{k}_with"] = 100 * em[k][has].mean(); r[f"mean_{k}_without"] = 100 * em[k][~has].mean()
            r[f"spearman_rate_{k}"] = float(spearmanr(rate, em[k]).statistic)
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "R4_modals_T01_T05.csv", index=False)
    dom = TH[idx].argmax(1)
    rows = []
    for k in ["T01", "T05"]:
        g = em[dom == TOP.index(k)]
        rows.append(dict(dominant=k, articles=len(g), **{f"pct_{w}": 100 * g.text.str.contains(r"\b" + w + r"\b").mean() for w in ["shall", "should", "may", "must", "endeavou?r"]}))
    g = em
    rows.append(dict(dominant="All eligible", articles=len(g), **{f"pct_{w}": 100 * g.text.str.contains(r"\b" + w + r"\b").mean() for w in ["shall", "should", "may", "must", "endeavou?r"]}))
    pd.DataFrame(rows).to_csv(OUT / "R4_modals_by_dominant.csv", index=False)
    
    cont = pd.read_csv(V1 / "results_phase1/S2_topic_continuity.csv")
    adj = cont[~cont.pair.str.contains("first")]
    rep["R5_median_adjacent_jsd_by_pair"] = adj.groupby("pair", sort=False).jsd_bits.median().round(3).to_dict()
    rep["R5_median_top10_overlap_by_pair"] = adj.groupby("pair", sort=False).top10_overlap.median().to_dict()
    json.dump(rep, open(OUT / "phase5_report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    for f in ["R1_dedicated_procedural_by_period", "R1_safeguard_provisions", "R1_safeguard_by_type", "R2_static_vs_dynamic_safeguard", "R4_modals_T01_T05", "R4_modals_by_dominant"]:
        print(f); print(pd.read_csv(OUT / f"{f}.csv").round(2).to_string())
    print(pd.read_csv(OUT / "R3_largest_word_changes.csv").iloc[[0, 2, 4]].to_string())

def _phase6():
    import sys, json, re
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy import sparse
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics.pairwise import cosine_similarity
    ROOT, V1, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(exist_ok=True)
    TOP = [f"T{k:02d}" for k in range(1, 17)]; CORE = ["T03", "T08", "T06", "T12", "T15"]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    B, SEED = 2000, 20261122
    b01 = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    rep = {}
    meta = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False, usecols=["doc_id", "treaty_id", "period", "eligible_primary"])
    el = b01(meta.eligible_primary); per = meta.period.to_numpy(int)
    C = np.load(ROOT / "data/counts_joint_full.npz", allow_pickle=False)
    X = sparse.csr_matrix((C["data"], C["indices"], C["indptr"]), shape=tuple(C["shape"])).astype(np.float64)
    vocab = json.load(open(ROOT / "data/vocabulary_joint_full.json")); V = len(vocab)
    P = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz")
    TH, BETA = P["theta"].astype(np.float64), P["beta"].astype(np.float64)
    S_ = np.load(ROOT / "model/runs_revision/REV_static_full_k16_s0_d0.005_outputs.npz")
    THs, Bs = S_["theta"].astype(np.float64), S_["beta"][0].astype(np.float64)

    def jsd(p, q):
        m = .5 * (p + q)
        kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.maximum(a, 1e-300) / np.maximum(b, 1e-300)), 0))
        return .5 * kl(p, m) + .5 * kl(q, m)

    def empirical_beta(theta, beta_t, rows):
        Xr = X[rows]; th = theta[rows]
        denom = th @ beta_t
        W = Xr.multiply(1 / np.maximum(denom, 1e-300)).tocsr()
        E = (th.T @ W) * beta_t
        return E / E.sum(1, keepdims=True), E.sum(1)

    
    Sm = cosine_similarity(BETA.mean(0), Bs); r_, c_ = linear_sum_assignment(-Sm); mt = dict(zip(r_, c_))
    order = [mt[k] for k in range(16)]
    base = np.zeros((6, 16, V)); demp = np.zeros((6, 16, V))
    for t in range(6):
        rows = np.flatnonzero(el & (per == t))
        b, _ = empirical_beta(THs, Bs, rows); base[t] = b[order]
        d_, _ = empirical_beta(TH, BETA[t], rows); demp[t] = d_
    rows = []
    for k in range(16):
        r = dict(topic=TOP[k], static_match_cos=float(Sm[k, mt[k]]),
                 jsd_first_last_DETM=jsd(BETA[0, k], BETA[5, k]), jsd_first_last_baseline=jsd(base[0, k], base[5, k]),
                 cos_DETM_baseline_mean=float(np.mean([cosine_similarity(BETA[t, k:k+1], base[t, k:k+1])[0, 0] for t in range(6)])),
                 corr_change_DETM_baseline=float(np.corrcoef(BETA[5, k] - BETA[0, k], base[5, k] - base[0, k])[0, 1]),
                 adj_jsd_DETM_median=float(np.median([jsd(BETA[t, k], BETA[t+1, k]) for t in range(5)])),
                 adj_jsd_baseline_median=float(np.median([jsd(base[t, k], base[t+1, k]) for t in range(5)])))
        
        ov = lambda A: np.mean([len(set(np.argsort(-A[t, k])[:10]) & set(np.argsort(-A[t+1, k])[:10])) for t in range(5)])
        r["top10_overlap_DETM"] = ov(BETA); r["top10_overlap_baseline"] = ov(base)
        rows.append(r)
    h1 = pd.DataFrame(rows); h1.to_csv(OUT / "H1_posthoc_baseline_topics.csv", index=False)
    from scipy.stats import spearmanr
    rep["H1_spearman_firstlast_jsd"] = round(float(spearmanr(h1.jsd_first_last_DETM, h1.jsd_first_last_baseline).statistic), 3)
    rep["H1_median_cos"] = round(float(h1.cos_DETM_baseline_mean.median()), 3)
    rep["H1_median_corr_change"] = round(float(h1.corr_change_DETM_baseline.median()), 3)
    sel = json.load(open(ROOT / "editorial/figure_selection.json"))["lexical"]
    rows = []
    for item in sel:
        k = TOP.index(item["topic"])
        for w in item["words"]:
            v = vocab.index(w)
            for t in range(6):
                rows.append(dict(topic=item["topic"], word=w, period=PL[t], DETM=100 * BETA[t, k, v], baseline=100 * base[t, k, v], DETM_empirical=100 * demp[t, k, v]))
    h1w = pd.DataFrame(rows); h1w.to_csv(OUT / "H1_posthoc_baseline_terms.csv", index=False)
    
    f = h1w[h1w.period.isin([PL[0], PL[5]])].pivot_table(index=["topic", "word"], columns="period", values=["DETM", "baseline"])
    agree = np.sign(f[("DETM", PL[5])] - f[("DETM", PL[0])]) == np.sign(f[("baseline", PL[5])] - f[("baseline", PL[0])])
    rep["H1_fig6_terms_same_direction"] = f"{int(agree.sum())}/{len(agree)}"
    
    init = np.load(ROOT / "model/runs_revision/PRIMARY_s0_init.npz")
    par = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_parameters.npz")
    A0, A = init["alpha_mu"], par["alpha_mu"]
    rep["H2_init_identical_across_periods_maxdiff"] = float(np.abs(A0 - A0[0:1]).max())
    rep["H2_rel_move_from_init_by_period"] = [round(float(np.linalg.norm(A[t] - A0[t]) / np.linalg.norm(A0[t])), 3) for t in range(6)]
    rep["H2_rel_adjacent_diff"] = [round(float(np.linalg.norm(A[t + 1] - A[t]) / np.linalg.norm(A[t])), 4) for t in range(5)]
    rep["H2_rho_rel_move"] = round(float(np.linalg.norm(par["rho"] - init["rho"]) / np.linalg.norm(init["rho"])), 3)
    rep["H2_alpha_norm_share_outside_first16"] = round(float(np.linalg.norm(A[:, :, 16:]) ** 2 / np.linalg.norm(A) ** 2), 3)
    rep["H2_rho_norm_share_outside_first16"] = round(float(np.linalg.norm(par["rho"][:, 16:]) ** 2 / np.linalg.norm(par["rho"]) ** 2), 3)
    rho = par["rho"]; rn = rho / np.linalg.norm(rho, axis=1, keepdims=True)
    nn = {}
    for w in ["safeguard", "arbitration", "panel", "customs_duties", "national_treatment", "intellectual_property", "investment",
              "digital", "sps", "rules_of_origin", "labour", "environmental", "dispute", "consultations"]:
        if w in vocab:
            s = rn @ rn[vocab.index(w)]; o = [i for i in np.argsort(-s) if vocab[i] != w][:6]
            nn[w] = [f"{vocab[i]} ({s[i]:.2f})" for i in o]
    pd.DataFrame([(k, "; ".join(v)) for k, v in nn.items()], columns=["term", "nearest_neighbours"]).to_csv(OUT / "H2_nearest_neighbours.csv", index=False)
    
    tr = pd.read_csv(ROOT / "results/joint_treaty_topics.csv")
    for c in ["is_continuity", "is_accession", "us_party", "eu_party", "efta_party", "uk_party"]:
        tr[c] = b01(tr[c]).astype(float)
    names = meta.drop_duplicates("treaty_id").set_index("treaty_id")
    nm = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False, usecols=["treaty_id", "treaty_name"]).drop_duplicates("treaty_id").set_index("treaty_id").treaty_name
    tr["name"] = tr.treaty_id.map(nm).fillna("")
    HELD = {"held_rcep_2020": ["ASEAN", "China", "Japan", "Korea", "Australia"], "held_usmca_2018": ["Canada", "Mexico"],
            "held_eu_japan_2018": ["Japan"], "held_cptpp_2018": ["Japan", "Australia", "Canada", "Chile", "Mexico"], "held_afcfta_2018": []}
    HUBS = {"Japan": r"\bJapan", "China": r"\bChina\b", "Korea": r"\bKorea", "ASEAN": r"\bASEAN", "Australia": r"\bAustralia",
            "Canada": r"\bCanada", "Chile": r"\bChile\b", "Mexico": r"\bMexico", "India": r"\bIndia\b", "Turkey": r"\bTurk"}
    for h, pat in HUBS.items():
        tr[h.lower() + "_party"] = [1.0 if (re.search(pat, n) or h in HELD.get(t, [])) else 0.0 for t, n in zip(tr.treaty_id, tr.name)]
    def hub(r):
        for h, col in [("EU", "eu_party"), ("US", "us_party"), ("EFTA", "efta_party"), ("UK", "uk_party")] + [(h, h.lower() + "_party") for h in HUBS]:
            if r[col] > 0:
                return "hub_" + h
        return "fam_" + str(r.family_id)
    tr["cluster"] = tr.apply(hub, axis=1)
    rep["H3_n_clusters"] = int(tr.cluster.nunique()); rep["H3_hub_sizes"] = tr.cluster[tr.cluster.str.startswith("hub")].value_counts().to_dict()
    rep["H3_instruments_in_hubs"] = int(tr.cluster.str.startswith("hub").sum())
    Y = tr[TOP].to_numpy(float); pr = tr.period.to_numpy(int)
    def design(extra=(), length=True):
        cols = [np.ones(len(tr))] + [(pr == t).astype(float) for t in range(1, 6)]
        if length: cols.append(np.log(tr.tokens.to_numpy(float)))
        for c in ["us_party", "eu_party", "efta_party", "uk_party", "is_continuity", "is_accession", *extra]:
            cols.append(tr[c].to_numpy(float))
        return np.column_stack(cols)
    def contrast_ci(Xd, clusters):
        cl, ci = np.unique(clusters, return_inverse=True); rng = np.random.default_rng(SEED)
        est = np.linalg.lstsq(Xd, Y, rcond=None)[0][5]; un = Y[pr == 5].mean(0) - Y[pr == 0].mean(0)
        bu, ba = [], []
        for _ in range(B):
            w = np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))[ci].astype(float)
            bu.append(np.average(Y[pr == 5], 0, w[pr == 5]) - np.average(Y[pr == 0], 0, w[pr == 0]))
            sw = np.sqrt(w); ba.append(np.linalg.lstsq(Xd * sw[:, None], Y * sw[:, None], rcond=None)[0][5])
        bu, ba = np.array(bu), np.array(ba)
        return un, np.quantile(bu, [.025, .975], 0), est, np.quantile(ba, [.025, .975], 0)
    rows = []
    for lab, cl in [("family", tr.family_id.astype(str).to_numpy()), ("hub", tr.cluster.to_numpy())]:
        un, uci, ad, aci = contrast_ci(design(), cl)
        for k in CORE + ["T11"]:
            i = TOP.index(k)
            rows.append(dict(clusters=lab, topic=k, change=100 * un[i], lo=100 * uci[0, i], hi=100 * uci[1, i], adj=100 * ad[i], adj_lo=100 * aci[0, i], adj_hi=100 * aci[1, i]))
    pd.DataFrame(rows).to_csv(OUT / "H3_hub_bootstrap.csv", index=False)
    
    fam = tr.family_id.astype(str).to_numpy(); extra = [h.lower() + "_party" for h in HUBS]
    rows = []
    for lab, Xd in [("primary", design()), ("without log length", design(length=False)), ("with additional hubs", design(extra=extra))]:
        keep = np.r_[True, Xd[:, 1:].std(0) > 0]; Xd = Xd[:, keep]
        un, uci, ad, aci = contrast_ci(Xd, fam)
        for k in CORE + ["T11"]:
            i = TOP.index(k); rows.append(dict(specification=lab, topic=k, adj=100 * ad[i], adj_lo=100 * aci[0, i], adj_hi=100 * aci[1, i]))
    pd.DataFrame(rows).to_csv(OUT / "H4_eq5_variants.csv", index=False)
    rep["H4_hub_counts"] = {h: int(tr[h.lower() + "_party"].sum()) for h in HUBS}
    
    nmin = min(int((el & (per == t)).sum()) for t in range(6)); rep["H5_nmin"] = nmin
    rng = np.random.default_rng(SEED); reps = 20; res = np.zeros((reps, 5, 16)); full = np.zeros((5, 16))
    emp_full = [empirical_beta(TH, BETA[t], np.flatnonzero(el & (per == t)))[0] for t in range(6)]
    for t in range(5):
        for k in range(16): full[t, k] = jsd(emp_full[t][k], emp_full[t + 1][k])
    for r in range(reps):
        emp = [empirical_beta(TH, BETA[t], rng.choice(np.flatnonzero(el & (per == t)), nmin, replace=False))[0] for t in range(6)]
        for t in range(5):
            for k in range(16): res[r, t, k] = jsd(emp[t][k], emp[t + 1][k])
    pairs = [f"{PL[t]}→{PL[t+1]}" for t in range(5)]
    h5 = pd.DataFrame(dict(pair=pairs, model_beta_median=[np.median([jsd(BETA[t, k], BETA[t + 1, k]) for k in range(16)]) for t in range(5)],
                           empirical_full_median=np.median(full, 1), empirical_equal_size_median=np.median(res.mean(0), 1)))
    h5.to_csv(OUT / "H5_equal_size_jsd.csv", index=False)
    json.dump(rep, open(OUT / "phase6_report.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    print(h1.round(3).to_string()); print(h5.round(3).to_string())
    print(pd.read_csv(OUT / "H3_hub_bootstrap.csv").round(2).to_string()); print(pd.read_csv(OUT / "H4_eq5_variants.csv").round(2).to_string())
    print(pd.read_csv(OUT / "H2_nearest_neighbours.csv").to_string())

def _phase7():
    import sys, json
    from pathlib import Path
    import numpy as np, pandas as pd
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics.pairwise import cosine_similarity
    ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
    TOP = [f"T{k:02d}" for k in range(1, 17)]; CORE = ["T03", "T08", "T06", "T12", "T15"]
    PL = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    b01 = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    meta = pd.read_csv(ROOT / "data/metadata.csv", low_memory=False, usecols=["doc_id", "treaty_id", "eligible_primary"])
    el = b01(meta.eligible_primary)
    tr = pd.read_csv(ROOT / "results/joint_treaty_topics.csv")
    for c in ["is_continuity", "is_accession", "us_party", "eu_party", "efta_party", "uk_party"]:
        tr[c] = b01(tr[c]).astype(float)
    P = np.load(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_outputs.npz"); BP = P["beta"]; bp = BP.mean(0)
    vocab = json.load(open(ROOT / "data/vocabulary_joint_full.json")); vs = vocab.index("safeguard")

    def contrasts(theta, fit):
        t = pd.DataFrame(theta[fit & el], columns=range(theta.shape[1])); t["treaty_id"] = meta.treaty_id.to_numpy()[fit & el]
        inst = t.groupby("treaty_id").mean(); j = tr.set_index("treaty_id").loc[inst.index]; per = j.period.to_numpy(int)
        Y = inst.to_numpy(); un = Y[per == 5].mean(0) - Y[per == 0].mean(0)
        X = np.column_stack([np.ones(len(j))] + [(per == q).astype(float) for q in range(1, 6)] + [np.log(j.tokens.to_numpy(float))] +
                            [j[c].to_numpy(float) for c in ["us_party", "eu_party", "efta_party", "uk_party", "is_continuity", "is_accession"]])
        ad = np.linalg.lstsq(X, Y, rcond=None)[0][5]
        return 100 * un, 100 * ad

    runs = [("archived", s, ROOT / f"model/runs/DETM_structured_full_k16_s{s}_nmf_outputs.npz") for s in (0, 1, 2)] + \
           [("revision", s, ROOT / f"model/runs_revision/REV_standard_full_k16_s{s}_d0.005_outputs.npz") for s in range(3, 13)]
    rows = []
    for src, s, f in runs:
        if not f.exists():
            continue
        z = np.load(f); b = z["beta"].mean(0); S = cosine_similarity(bp, b); r, c = linear_sum_assignment(-S)
        un, ad = contrasts(z["theta"], z["fit_mask"].astype(bool))
        for i, j in zip(r, c):
            rows.append(dict(seed=s, source=src, topic=TOP[i], cos=S[i, j], change=un[j], adj=ad[j],
                             safeguard_last=100 * float(z["beta"][5, j, vs]) if TOP[i] == "T03" else np.nan))
    sd = pd.DataFrame(rows); sd.to_csv(OUT / "S_seeds_contrasts.csv", index=False)
    prim = sd[sd.seed == 0].set_index("topic")
    summ = []
    for k in TOP:
        g = sd[(sd.topic == k) & (sd.seed != 0)]; p = prim.loc[k]
        ok = (g.cos >= .8) & (np.sign(g.change) == np.sign(p.change))
        oka = (g.cos >= .8) & (np.sign(g.adj) == np.sign(p.adj))
        summ.append(dict(topic=k, n_alt=len(g), primary_change=p.change, matched_same_sign=int(ok.sum()), matched_same_sign_adj=int(oka.sum()),
                         median_cos=g.cos.median(), min_cos=g.cos.min(), change_median=g.change.median(), change_min=g.change.min(), change_max=g.change.max()))
    sm = pd.DataFrame(summ); sm.to_csv(OUT / "S_seeds_summary.csv", index=False)
    rep = {"n_seeds": int(sd.seed.nunique())}
    rep["safeguard_last_by_seed"] = sd[sd.topic == "T03"].set_index("seed").safeguard_last.round(2).to_dict()
    
    fi = ROOT / "model/runs_revision/REV_independent_full_k16_s0_d0.005_outputs.npz"
    if fi.exists():
        z = np.load(fi); BI = z["beta"]; bi = BI.mean(0)
        S = cosine_similarity(bp, bi); r, c = linear_sum_assignment(-S); m = dict(zip(r, c))
        rep["IND_mean_matched_cos"] = round(float(np.mean([S[i, m[i]] for i in range(16)])), 3)
        
        adjP = [[float(cosine_similarity(BP[t, k:k+1], BP[t+1, k:k+1])[0, 0]) for t in range(5)] for k in range(16)]
        adjI = [[float(cosine_similarity(BI[t, m[k]:m[k]+1], BI[t+1, m[k]:m[k]+1])[0, 0]) for t in range(5)] for k in range(16)]
        rep["IND_adjacent_cos_median_primary"] = round(float(np.median(adjP)), 3); rep["IND_adjacent_cos_median_indep"] = round(float(np.median(adjI)), 3)
        rep["IND_adjacent_cos_min_primary"] = round(float(np.min(adjP)), 3); rep["IND_adjacent_cos_min_indep"] = round(float(np.min(adjI)), 3)
        
        def swaps(Bm):
            n = 0
            for t in range(5):
                Sx = cosine_similarity(Bm[t], Bm[t + 1]); rr, cc = linear_sum_assignment(-Sx); n += int((rr != cc).sum())
            return n
        rep["IND_identity_swaps_primary"] = swaps(BP); rep["IND_identity_swaps_indep"] = swaps(BI)
        
        rep["IND_first_last_cos_median_primary"] = round(float(np.median([cosine_similarity(BP[0, k:k+1], BP[5, k:k+1])[0, 0] for k in range(16)])), 3)
        rep["IND_first_last_cos_median_indep"] = round(float(np.median([cosine_similarity(BI[0, m[k]:m[k]+1], BI[5, m[k]:m[k]+1])[0, 0] for k in range(16)])), 3)
        un, ad = contrasts(z["theta"], z["fit_mask"].astype(bool))
        rep["IND_core"] = {k: dict(cos=round(float(S[TOP.index(k), m[TOP.index(k)]]), 3), change=round(float(un[m[TOP.index(k)]]), 2), adj=round(float(ad[m[TOP.index(k)]]), 2)) for k in TOP}
        rep["IND_safeguard_T03"] = [round(100 * float(BI[t, m[2], vs]), 2) for t in range(6)]
        ini = np.load(ROOT / "model/runs_revision/REV_independent_full_k16_s0_d0.005_init.npz")
        par = np.load(ROOT / "model/runs_revision/REV_independent_full_k16_s0_d0.005_parameters.npz")
        A0, A = ini["alpha_mu"], par["alpha_mu"]
        rep["IND_rel_move_from_init"] = [round(float(np.linalg.norm(A[t] - A0[t]) / np.linalg.norm(A0[t])), 3) for t in range(6)]
        rep["IND_rel_adjacent_diff"] = [round(float(np.linalg.norm(A[t + 1] - A[t]) / np.linalg.norm(A[t])), 4) for t in range(5)]
        mi = json.load(open(ROOT / "model/runs_revision/REV_independent_full_k16_s0_d0.005_metadata.json"))
        rep["IND_final_nll"] = round(mi["final"]["nll"], 2)
        mp = pd.read_csv(ROOT / "model/runs/DETM_structured_full_k16_s0_nmf_training.csv").iloc[-1]
        rep["PRIMARY_final_nll"] = round(float(mp.nll), 2)
    json.dump(rep, open(OUT / "phase7_report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False)); print(sm.round(2).to_string())

def _table4():
    import sys, json, re
    from pathlib import Path
    import numpy as np, pandas as pd

    def load_labels(p):
        import json as _j, re as _r
        from pathlib import Path as _P
        p = _P(p)
        if p.suffix == ".json":
            return _j.loads(p.read_text(encoding="utf-8"))
        return dict(_r.findall(r"^\| (T\d\d) \| ([^|]+?) \|", p.read_text(encoding="utf-8"), flags=_r.M))
    ROOT, D = Path(sys.argv[1]), Path(sys.argv[2])
    LAB = load_labels(sys.argv[3])
    tc = pd.read_csv(ROOT / "results/temporal_contrasts.csv"); tc = tc[tc.contrast == "first_to_last"].set_index("topic")
    jp = pd.read_csv(ROOT / "results/joint_prevalence.csv").pivot(index="topic", columns="period", values="mean") * 100
    mult = pd.read_csv(D / "results_phase1/S3_multiplicity.csv").set_index("topic")
    seeds = pd.read_csv(D / "results_phase7/S_seeds_summary.csv").set_index("topic")
    rc = pd.read_csv(D / "results_phase2/R_contrasts.csv"); r7 = json.load(open(D / "results_phase7/phase7_report.json"))
    def f(x, sign=False):
        s = f"{x:+.2f}" if sign else f"{x:.2f}"; return s.replace("-", "−")
    def pv(x): return "<0.001" if x < 0.0005 else f"{x:.3f}"
    refit = {}
    runs = [r for r in rc.run.unique() if r != "primary"]
    for t in rc.topic.unique():
        if t.endswith("part"): continue
        p = rc[(rc.run == "primary") & (rc.topic == t)].iloc[0]; n = 0
        for r in runs:
            g = rc[(rc.run == r) & (rc.topic == t)]
            if g.empty: continue
            mg = g[g.match.str.contains("+", regex=False)]; x = mg.iloc[0] if len(mg) else g.iloc[0]
            n += int((x.lo > 0 or x.hi < 0) and np.sign(x.change) == np.sign(p.change))
        
        ind = r7.get("IND_core", {}).get(t)
        tot = len(runs)
        if ind is not None:
            tot += 1; n += int(ind["cos"] >= .8 and np.sign(ind["change"]) == np.sign(p.change))
        refit[t] = (n, tot)
    rows, classes = [], {}
    for t in [f"T{k:02d}" for k in range(1, 17)]:
        r = tc.loc[t]; s = seeds.loc[t]; hp = mult.loc[t, "holm_adjusted"]
        U = r.lo_pp > 0 or r.hi_pp < 0
        Aci = r.adjusted_lo_pp > 0 or r.adjusted_hi_pp < 0
        Ah = Aci and hp < 0.05
        S = s.matched_same_sign >= np.ceil(0.8 * s.n_alt)
        Rf = refit.get(t); Rok = (Rf is None) or (Rf[0] >= Rf[1] - 2)
        if U and Ah and S and Rok: c = "R"
        elif U and Aci and S: c = "F"
        elif U and not Aci and S: c = "C"
        elif U and Aci and not S: c = "S"
        elif (not U) and Ah and S: c = "A"
        else: c = "W"
        classes[t] = c
        rows.append((c, abs(r.change_pp), f"| {t} {LAB[t]} | {jp.loc[t, 0]:.2f} | {jp.loc[t, 5]:.2f} | {f(r.change_pp, True)} [{f(r.lo_pp)}, {f(r.hi_pp)}] | "
                     f"{f(r.adjusted_pp, True)} [{f(r.adjusted_lo_pp)}, {f(r.adjusted_hi_pp)}] | {pv(hp)} | {int(s.matched_same_sign)}/{int(s.n_alt)} | "
                     f"{(str(Rf[0]) + '/' + str(Rf[1])) if Rf else '—'} | {c} |"))
    order = {"R": 0, "F": 1, "C": 2, "S": 3, "A": 4, "W": 5}
    rows.sort(key=lambda x: (order[x[0]], -x[1]))
    hdr = ["| Topic | 1995–99 | 2020–25 | Unadjusted Δ [95% CI] | Adjusted Δ [95% CI] | Holm p (adjusted) | Seeds | Refits | Class |",
           "|:----------------------|--------:|--------:|:--------------------|:--------------------|:--:|:--:|:--:|:-----:|"]
    (D / "results_phase7/table3.md").write_text("\n".join(hdr + [r[2] for r in rows]) + "\n")
    json.dump({"classes": classes, "refits": refit}, open(D / "results_phase7/table3_classes.json", "w"), indent=1)
    print("\n".join(hdr + [r[2] for r in rows])); print(classes)

def _eval_materials():
    import csv, json, random, re, sys, hashlib, os
    from collections import defaultdict
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    ROOT, OUT = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    SEED = 20261124
    V = str(ROOT)

    
    CODEBOOK = [
     ("T01", "Obligation scope and reservations", "Provisions that delimit which obligations apply to which measures, sectors, or levels of government, including reservations and schedules of non-conforming measures."),
     ("T02", "Origin rules and eligibility", "Rules determining whether goods qualify as originating, including materials, production processes, tariff-classification and value criteria, and origin certification."),
     ("T03", "Tariff disciplines and safeguards", "Customs duties and charges of equivalent effect, tariff elimination, and temporary safeguard measures responding to import surges or injury."),
     ("T04", "Consultations and procedural coordination", "Requests, consultations, notifications, and time limits through which the parties communicate and try to resolve implementation issues before adjudication."),
     ("T05", "Cooperation and development objectives", "Statements of cooperation, development, capacity building, and international standards across economic, social, and environmental areas."),
     ("T06", "Product definitions and sectoral regulation", "Definitions and coverage of specific products (agricultural, industrial, or digital), geographical indications, and sanitary and phytosanitary conditions."),
     ("T07", "Regulatory information and confidentiality", "Publication of laws and regulations, transparency, the provision and protection of information, and related competition and enforcement language."),
     ("T08", "WTO rights, exceptions, and emergency measures", "Retained WTO/GATT rights and obligations, general and security exceptions, and measures addressing emergencies or balance-of-payments difficulties."),
     ("T09", "Services supply and procurement", "Market access and treatment of services and service suppliers, sector-specific services (e.g., telecommunications, transport), and government procurement."),
     ("T10", "Goods entry and origin conditions", "Importation, exportation, customs procedures, temporary admission, transit, and other conditions for the entry of goods into a territory."),
     ("T11", "Entry into force and final clauses", "Signature, ratification, deposit, entry into force, accession, amendment, duration, and termination of the instrument."),
     ("T12", "Panels and arbitration proceedings", "Establishment and composition of panels or tribunals, arbitration procedures, reports, and time limits in state-to-state or investor-state disputes."),
     ("T13", "Investment and financial treatment", "Treatment of investors, investments, enterprises, and financial institutions and services, including national and most-favoured-nation treatment."),
     ("T14", "Recognition, conformity, and authorization", "Technical regulations, conformity assessment, licensing and authorization procedures, and recognition of qualifications."),
     ("T15", "Joint institutions and implementation", "Establishment, composition, functions, and decisions of joint committees, subcommittees, and other treaty bodies overseeing implementation."),
     ("T16", "Administrative review and rights protection", "Administrative and judicial review, due process, and the protection and enforcement of intellectual property and other rights."),
    ]
    TOPICS = [c[0] for c in CODEBOOK]
    LABEL = {c[0]: c[1] for c in CODEBOOK}
    NONE_CODE = "T00"

    def clean(w): return w.replace("_", " ")

    
    labels = {t["topic"]: t for t in json.load(open(f"{V}/editorial/topic_labels.json", encoding="utf-8"))["topics"]}
    TOP10 = {t: [clean(w) for w in labels[t]["words"]] for t in TOPICS}
    LONG = defaultdict(set)
    for r in csv.DictReader(open(f"{V}/results/topic_words.csv", encoding="utf-8")):
        if r["ranking"] == "probability":
            LONG[r["topic"]].add(clean(r["word"]))
    sheet = list(csv.DictReader(open(f"{V}/results/validation/blinded_review_240.csv", encoding="utf-8-sig")))
    sample_ids = {r["doc_id"] for r in sheet}
    diverse = list(csv.DictReader(open(f"{V}/results/period_diverse_articles.csv", encoding="utf-8-sig")))

    
    rng = random.Random(SEED)
    freq = defaultdict(int)
    for t in TOPICS:
        for w in TOP10[t]: freq[w] += 1
    
    GENERIC = {"not", "non", "may", "does", "set", "sub", "time", "date", "following", "having", "effect", "apply", "applied",
               "provide", "make", "ensure", "related", "areas", "matter", "matters", "concerned", "taking", "relating", "listed",
               "available", "territory", "state", "states", "member", "measure", "measures", "trade", "international", "period",
               "rate", "extent", "conditions", "obligations", "request", "procedures", "requirements", "right", "rights", "body", "bodies",
               "authorities", "established", "meet", "entry", "force", "union", "republic", "european", "public", "information",
               "good", "goods", "prevent", "necessary", "application", "service", "services", "product", "products"}
    items = []
    for t in TOPICS:
        used_sources = set()
        for set_no, words in ((1, TOP10[t][:5]), (2, TOP10[t][5:10])):
            cands = []
            for u in TOPICS:
                if u == t or u in used_sources: continue
                for w in TOP10[u]:
                    if w in LONG[t] or w in TOP10[t] or freq[w] > 1 or w in GENERIC: continue
                    cands.append((u, w))
            u, intruder = rng.choice(sorted(cands))
            used_sources.add(u)
            shown = words + [intruder]
            rng.shuffle(shown)
            items.append(dict(topic=t, set=set_no, words=shown, intruder=intruder, intruder_source=u))
    rng.shuffle(items)
    for i, it in enumerate(items, 1): it["item_id"] = f"B{i:02d}"

    
    def excerpt(text, n=120):
        w = text.split()
        return " ".join(w[:n]) + (" …" if len(w) > n else "")
    examples = {}
    for t in TOPICS:
        rows = sorted([r for r in diverse if r["topic"] == t and r["doc_id"] not in sample_ids], key=lambda r: -float(r["weight"]))
        chosen, periods = [], set()
        for r in rows:
            if r["period"] in periods: continue
            chosen.append(r); periods.add(r["period"])
            if len(chosen) == 3: break
        examples[t] = chosen

    
    F = "Arial"
    HDR = PatternFill("solid", fgColor="1F3864"); HFONT = Font(name=F, bold=True, color="FFFFFF", size=10)
    INPUT = PatternFill("solid", fgColor="FFF2CC"); EXF = PatternFill("solid", fgColor="EDEDED")
    BODY = Font(name=F, size=10); BOLD = Font(name=F, size=10, bold=True); ITAL = Font(name=F, size=9, italic=True, color="595959")
    THIN = Side(style="thin", color="BFBFBF"); BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
    WRAP = Alignment(wrap_text=True, vertical="top")

    def title_block(ws, title, lines, ncols):
        ws["A1"] = title; ws["A1"].font = Font(name=F, size=13, bold=True)
        for i, l in enumerate(lines, 2):
            ws.cell(i, 1, l).font = ITAL
            ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=ncols)

    def header(ws, row, names, widths):
        for j, (n, w) in enumerate(zip(names, widths), 1):
            c = ws.cell(row, j, n); c.font = HFONT; c.fill = HDR; c.alignment = Alignment(wrap_text=True, vertical="center"); c.border = BOX
            ws.column_dimensions[c.column_letter].width = w
        ws.freeze_panes = ws.cell(row + 1, 1)

    def put(ws, r, c, v, fill=None, font=BODY):
        cell = ws.cell(r, c, v); cell.font = font; cell.alignment = WRAP; cell.border = BOX
        if fill: cell.fill = fill
        return cell

    def rowheight(text_len_chars, width_chars, line_pt=13, minimum=30):
        lines = max(1, int(text_len_chars / max(1, width_chars * 1.1)) + 1)
        return min(409, max(minimum, lines * line_pt))

    LEGEND = "Legend: yellow cells are for your answers; grey rows are examples and are not scored. Do not edit other cells, insert rows, or re-sort the sheet."

    
    key_orders = {}
    for rater, rseed in (("A", SEED + 1), ("B", SEED + 2)):
        r_rng = random.Random(rseed)

        
        wb = Workbook(); ws = wb.active; ws.title = "Task_B_Word_Intrusion"
        n = len(items)
        title_block(ws, f"Part 1 - Task B: Word intrusion (Rater {rater})", [
            "Each row shows six words. Five come from one topic of a statistical model of trade-agreement texts; one does not belong.",
            "Select the word that does not belong in column H. If you cannot decide, choose your best guess and mark 'unsure' in column I.",
            LEGEND], 10)
        ws["J1"] = "Completed"; ws["J1"].font = BOLD
        ws["K1"] = f'=COUNTA(H8:H{7 + n})&" / {n}"'; ws["K1"].font = BOLD
        header(ws, 6, ["Item", "Word 1", "Word 2", "Word 3", "Word 4", "Word 5", "Word 6", "Your answer (word that does not belong)", "Unsure? (yes/blank)", "Comment"],
               [10, 16, 16, 16, 16, 16, 16, 30, 12, 30])
        ex = ["EXAMPLE", "apple", "banana", "cherry", "tractor", "grape", "mango", "tractor", "", "illustration only"]
        for j, v in enumerate(ex, 1): put(ws, 7, j, v, EXF, ITAL)
        ritems = items[:]; r_rng.shuffle(ritems)
        for i, it in enumerate(ritems):
            r = 8 + i
            put(ws, r, 1, it["item_id"], font=BOLD)
            for j, w in enumerate(it["words"], 2): put(ws, r, j, w)
            dv = DataValidation(type="list", formula1='"' + ",".join(it["words"]) + '"', allow_blank=True); ws.add_data_validation(dv)
            put(ws, r, 8, None, INPUT); dv.add(ws.cell(r, 8))
            dvu = DataValidation(type="list", formula1='"yes"', allow_blank=True); ws.add_data_validation(dvu)
            put(ws, r, 9, None, INPUT); dvu.add(ws.cell(r, 9))
            put(ws, r, 10, None, INPUT)
        ws.page_setup.orientation = "landscape"
        wb.save(f"{OUT}/Rater_{rater}_Part1_TaskB.xlsx")
        key_orders[(rater, "B")] = [it["item_id"] for it in ritems]

        
        wb = Workbook(); wa = wb.active; wa.title = "Task_A_Label_Adequacy"
        title_block(wa, f"Part 2 - Task A: Label adequacy (Rater {rater})", [
            "For each topic, read the ten most probable words and the three example article excerpts, then rate how well the LABEL describes what the topic is about.",
            "Scale: 1 = does not describe it at all; 2 = poorly; 3 = partly; 4 = well; 5 = very well. Optionally suggest a better label.",
            LEGEND], 9)
        wa["J1"] = "Completed"; wa["J1"].font = BOLD
        wa["K1"] = '=COUNTA(G8:G23)&" / 16"'; wa["K1"].font = BOLD
        header(wa, 6, ["Topic", "Label to evaluate", "Ten most probable words", "Example 1", "Example 2", "Example 3", "Rating (1-5)", "Suggested alternative label (optional)", "Comment"],
               [10, 22, 26, 45, 45, 45, 10, 24, 28])
        for j, v in enumerate(["EXAMPLE", "Fruit prices", "price, apple, cost, banana, market", "(excerpt)", "(excerpt)", "(excerpt)", 4, "Fruit market prices", "illustration only"], 1):
            put(wa, 7, j, v, EXF, ITAL)
        order = TOPICS[:]; r_rng.shuffle(order)
        dvr = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
                             showErrorMessage=True, error="Enter a whole number from 1 to 5."); wa.add_data_validation(dvr)
        for i, t in enumerate(order):
            r = 8 + i
            put(wa, r, 1, t, font=BOLD); put(wa, r, 2, LABEL[t], font=BOLD); put(wa, r, 3, ", ".join(TOP10[t]))
            lens = []
            for k, e in enumerate(examples[t]):
                txt = f'{e["treaty_name"]} ({e["year"]}), {e["article"]}' + (f' "{e["article_title"]}"' if e["article_title"] else "") + ": " + excerpt(e["text"])
                put(wa, r, 4 + k, txt); lens.append(len(txt))
            put(wa, r, 7, None, INPUT); dvr.add(wa.cell(r, 7)); put(wa, r, 8, None, INPUT); put(wa, r, 9, None, INPUT)
            wa.row_dimensions[r].height = rowheight(max(lens), 45)
        key_orders[(rater, "A")] = order

        wc = wb.create_sheet("Task_C_Article_Topics")
        title_block(wc, f"Part 2 - Task C: Article-topic assignment (Rater {rater})", [
            "For each article, choose the ONE topic from the Codebook sheet that best describes the article as a whole (column H). A second topic (column I) is optional.",
            "Use T00 only if no topic fits at all. Rate your confidence 1-5 (column J). Long texts: select the cell and read it in the formula bar, or widen the row.",
            LEGEND], 11)
        wc["L1"] = "Completed"; wc["L1"].font = BOLD
        wc["M1"] = '=COUNTA(H8:H247)&" / 240"'; wc["M1"].font = BOLD
        header(wc, 6, ["Case", "Agreement", "Year", "Chapter", "Article", "Article title", "Article text", "Primary topic", "Secondary topic (optional)", "Confidence (1-5)", "Comment"],
               [10, 22, 7, 18, 9, 18, 80, 11, 13, 11, 24])
        ex = next(e for e in diverse if e["topic"] == "T12" and e["doc_id"] not in sample_ids)
        exv = ["EXAMPLE", ex["treaty_name"], ex["year"], ex["chapter"], ex["article"], ex["article_title"], excerpt(ex["text"], 60), "T12", "T04", 4, "illustration only"]
        for j, v in enumerate(exv, 1): put(wc, 7, j, v, EXF, ITAL)
        wc.row_dimensions[7].height = 60
        codes = [NONE_CODE] + TOPICS
        dvp = DataValidation(type="list", formula1='"' + ",".join(codes) + '"', allow_blank=True, showErrorMessage=True, error="Choose a code from the list."); wc.add_data_validation(dvp)
        dvs = DataValidation(type="list", formula1='"' + ",".join(TOPICS) + '"', allow_blank=True, showErrorMessage=True, error="Choose a code from the list."); wc.add_data_validation(dvs)
        dvc = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True, showErrorMessage=True, error="Enter a whole number from 1 to 5."); wc.add_data_validation(dvc)
        corder = sheet[:]; r_rng.shuffle(corder)
        for i, s in enumerate(corder):
            r = 8 + i
            vals = [s["review_case_id"], s["treaty_name"], int(s["year"]), s["chapter"], s["article"], s["article_title"], s["full_article_text"]]
            for j, v in enumerate(vals, 1): put(wc, r, j, v, font=BOLD if j == 1 else BODY)
            for j in (8, 9, 10, 11): put(wc, r, j, None, INPUT)
            dvp.add(wc.cell(r, 8)); dvs.add(wc.cell(r, 9)); dvc.add(wc.cell(r, 10))
            wc.row_dimensions[r].height = rowheight(len(s["full_article_text"]), 80)
        key_orders[(rater, "C")] = [s["review_case_id"] for s in corder]

        wk = wb.create_sheet("Codebook")
        title_block(wk, "Codebook: topic definitions for Task C", ["Definitions were fixed by the authors before rating. Topics may overlap; choose the best overall fit."], 4)
        header(wk, 4, ["Code", "Label", "Definition", "Ten most probable words"], [8, 30, 70, 50])
        for i, (t, lab, d) in enumerate([(NONE_CODE, "None fits", "Use only if no topic describes the article at all.")] + CODEBOOK):
            r = 5 + i
            put(wk, r, 1, t, font=BOLD); put(wk, r, 2, lab, font=BOLD); put(wk, r, 3, d); put(wk, r, 4, ", ".join(TOP10[t]) if t in TOP10 else "")
            wk.row_dimensions[r].height = 42

        wb.save(f"{OUT}/Rater_{rater}_Part2_TasksA_C.xlsx")

    
    wb = Workbook(); ws = wb.active; ws.title = "TaskB_key"
    ws.append(["item_id", "topic", "set (1 = words 1-5, 2 = words 6-10)", "intruder", "intruder_source_topic", "word_1", "word_2", "word_3", "word_4", "word_5", "word_6"])
    for it in sorted(items, key=lambda x: x["item_id"]):
        ws.append([it["item_id"], it["topic"], it["set"], it["intruder"], it["intruder_source"]] + it["words"])
    wo = wb.create_sheet("Presentation_orders")
    wo.append(["rater", "task", "position", "id"])
    for (rt, task), ids in key_orders.items():
        for p, x in enumerate(ids, 1): wo.append([rt, task, p, x])
    wx = wb.create_sheet("TaskA_examples")
    wx.append(["topic", "example_no", "doc_id", "treaty_name", "year", "article", "model_weight", "period"])
    for t in TOPICS:
        for k, e in enumerate(examples[t], 1):
            wx.append([t, k, e["doc_id"], e["treaty_name"], int(e["year"]), e["article"], float(e["weight"]), int(e["period"])])
    wm = wb.create_sheet("Manifest")
    for k, v in [("seed", SEED), ("rater_seeds", "A = seed+1, B = seed+2"), ("task_C_source", "results/validation/blinded_review_240.csv"),
                 ("task_C_model_reference", "results/validation/separate_model_reference_key.csv (keep away from raters)"),
                 ("intruder_rule", "content word from another topic's top-10 (time-averaged), absent from the target topic's top-30 probability list in every period, in no other topic's top-10, and not in the generic-token exclusion list; each topic's two sets draw intruders from different source topics")]:
        wm.append([k, v])
    wb.save(f"{OUT}/AUTHORS_ONLY_answer_key.xlsx")
    print("items", len(items), "examples", {t: len(v) for t, v in examples.items()})

def _eval_analyze():
    import argparse, csv, hashlib, json, os
    from collections import Counter, defaultdict
    import numpy as np
    from openpyxl import load_workbook

    B_BOOT = 2000
    SEED = 20261125
    TOPICS = [f"T{k:02d}" for k in range(1, 17)]
    MIN_TOPIC_N = 10

    
    def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
    def clean(v): return None if v is None or str(v).strip() == "" else str(v).strip()

    def cohen_kappa(x, y, labels=None):
        pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
        if not pairs: return float("nan")
        labels = labels or sorted({a for a, _ in pairs} | {b for _, b in pairs})
        n = len(pairs); po = sum(a == b for a, b in pairs) / n
        ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
        pe = sum(ca[l] * cb[l] for l in labels) / n ** 2
        return float("nan") if pe == 1 else (po - pe) / (1 - pe)

    def weighted_kappa(x, y, cats=(1, 2, 3, 4, 5)):
        pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
        if len(pairs) < 2: return float("nan")
        k = len(cats); idx = {c: i for i, c in enumerate(cats)}
        O = np.zeros((k, k))
        for a, b in pairs: O[idx[a], idx[b]] += 1
        O /= O.sum(); E = np.outer(O.sum(1), O.sum(0))
        W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
        den = (W * E).sum()
        return float("nan") if den == 0 else 1 - (W * O).sum() / den

    def boot_ci(fn, n, rng):
        vals = []
        for _ in range(B_BOOT):
            v = fn(rng.integers(0, n, n))
            if v == v: vals.append(v)
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None]

    def r(x, d=3): return None if x is None or x != x else round(float(x), d)

    
    def read_sheet(path, sheet, first_row, cols):
        ws = load_workbook(path, data_only=True)[sheet]
        out = []
        for row in ws.iter_rows(min_row=first_row, values_only=True):
            if row[0] is None or str(row[0]).startswith("EXAMPLE"): continue
            out.append({k: row[i] for k, i in cols.items()})
        return out

    def read_rater(p1, p2):
        b = read_sheet(p1, "Task_B_Word_Intrusion", 8, {"item": 0, "w": slice(1, 7), "answer": 7, "unsure": 8})
        b = {x["item"]: {"answer": clean(x["answer"]), "unsure": clean(x["unsure"]) == "yes"} for x in
             [{"item": row["item"], "answer": row["answer"], "unsure": row["unsure"]} for row in b]}
        a = read_sheet(p2, "Task_A_Label_Adequacy", 8, {"topic": 0, "rating": 6})
        a = {x["topic"]: (int(x["rating"]) if clean(x["rating"]) else None) for x in a}
        c = read_sheet(p2, "Task_C_Article_Topics", 8, {"case": 0, "primary": 7, "secondary": 8, "conf": 9})
        c = {x["case"]: {"primary": clean(x["primary"]), "secondary": clean(x["secondary"]),
                         "conf": int(x["conf"]) if clean(x["conf"]) else None} for x in c}
        return b, a, c

    
    def main():
        ap = argparse.ArgumentParser()
        for k in ("a1", "a2", "b1", "b2", "key", "model", "out"): ap.add_argument("--" + k, required=True)
        g = ap.parse_args(); os.makedirs(g.out, exist_ok=True)
        rng = np.random.default_rng(SEED)
        report = {"protocol": "v1.1", "bootstrap_resamples": B_BOOT, "seed": SEED,
                  "input_sha256": {k: sha(getattr(g, k)) for k in ("a1", "a2", "b1", "b2", "key", "model")}}

        RA, RB = read_rater(g.a1, g.a2), read_rater(g.b1, g.b2)
        keywb = load_workbook(g.key, data_only=True)["TaskB_key"]
        key = {row[0]: {"topic": row[1], "intruder": str(row[3])} for row in keywb.iter_rows(min_row=2, values_only=True) if row[0]}
        model = {}
        with open(g.model, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                th = np.array([float(row[t]) for t in TOPICS])
                order = np.argsort(-th)
                model[row["review_case_id"]] = {"dominant": TOPICS[order[0]], "top2": {TOPICS[order[0]], TOPICS[order[1]]},
                                                "weight": float(th[order[0]]), "w_incl": float(row["inverse_article_inclusion_weight"])}

        
        items = sorted(key)
        corr = {}
        for name, R in (("A", RA[0]), ("B", RB[0])):
            corr[name] = [None if R.get(i, {}).get("answer") is None else
                          R[i]["answer"].lower() == key[i]["intruder"].lower() for i in items]
        tb = {"items": len(items), "chance": round(1 / 6, 3)}
        for name in ("A", "B"):
            v = [c for c in corr[name] if c is not None]
            arr = np.array([np.nan if c is None else float(c) for c in corr[name]])
            tb[f"rater_{name}"] = {"answered": len(v), "blank": len(items) - len(v), "accuracy": r(np.mean(v)) if v else None,
                                   "ci95": [r(x) for x in boot_ci(lambda ix: np.nanmean(arr[ix]), len(items), rng)],
                                   "unsure_marked": sum(1 for i in items if (RA if name == "A" else RB)[0].get(i, {}).get("unsure"))}
        both = np.array([[np.nan if c is None else float(c) for c in corr[n]] for n in ("A", "B")])
        tb["pooled"] = {"accuracy": r(np.nanmean(both)),
                        "ci95": [r(x) for x in boot_ci(lambda ix: np.nanmean(both[:, ix]), len(items), rng)]}
        tb["kappa_correctness"] = r(cohen_kappa(corr["A"], corr["B"], [True, False]))
        per_topic = defaultdict(list)
        for j, i in enumerate(items):
            for n in ("A", "B"):
                if corr[n][j] is not None: per_topic[key[i]["topic"]].append(corr[n][j])
        tb["topic_precision"] = {t: {"correct": sum(v), "judgments": len(v), "flag_weak": sum(v) <= 1} for t, v in sorted(per_topic.items())}
        report["task_B"] = tb

        
        xa = [RA[1].get(t) for t in TOPICS]; xb = [RB[1].get(t) for t in TOPICS]
        ta = {"per_topic": {}}
        for t, a, b in zip(TOPICS, xa, xb):
            v = [x for x in (a, b) if x is not None]
            ta["per_topic"][t] = {"rater_A": a, "rater_B": b, "mean": r(np.mean(v), 2) if v else None, "flag_below_3": bool(v and np.mean(v) < 3)}
        allv = [x for x in xa + xb if x is not None]
        ta["overall_mean"] = r(np.mean(allv), 2) if allv else None
        ta["share_4_or_5"] = r(np.mean([x >= 4 for x in allv])) if allv else None
        ta["quadratic_weighted_kappa"] = r(weighted_kappa(xa, xb))
        ta["blank"] = {"A": xa.count(None), "B": xb.count(None)}
        report["task_A"] = ta

        
        cases = sorted(model)
        pa = [RA[2].get(c, {}).get("primary") for c in cases]; pb = [RB[2].get(c, {}).get("primary") for c in cases]
        sa = [RA[2].get(c, {}).get("secondary") for c in cases]; sb = [RB[2].get(c, {}).get("secondary") for c in cases]
        md = [model[c]["dominant"] for c in cases]
        n = len(cases)
        tc = {"articles": n, "blank_primary": {"A": pa.count(None), "B": pb.count(None)},
              "T00_count": {"A": pa.count("T00"), "B": pb.count("T00")}}
        raw = lambda ix: np.mean([pa[i] == pb[i] for i in ix if pa[i] and pb[i]])
        kap = lambda ix: cohen_kappa([pa[i] for i in ix], [pb[i] for i in ix])
        lenient = lambda ix: np.mean([(pa[i] == pb[i]) or (pa[i] == sb[i]) or (pb[i] == sa[i]) for i in ix if pa[i] and pb[i]])
        ix = np.arange(n)
        tc["inter_rater"] = {"kappa": r(kap(ix)), "kappa_ci95": [r(x) for x in boot_ci(kap, n, rng)],
                             "raw_agreement": r(raw(ix)), "raw_ci95": [r(x) for x in boot_ci(raw, n, rng)],
                             "lenient_agreement": r(lenient(ix))}
        fm = Counter(md)
        tc["rater_model"] = {}
        for name, P in (("A", pa), ("B", pb)):
            top1 = lambda ix, P=P: np.mean([P[i] == md[i] for i in ix if P[i]])
            top2 = lambda ix, P=P: np.mean([P[i] in model[cases[i]]["top2"] for i in ix if P[i]])
            kpm = lambda ix, P=P: cohen_kappa([P[i] for i in ix], [md[i] for i in ix])
            fr = Counter(x for x in P if x); nr = sum(fr.values())
            chance = sum(fr[k] / nr * fm[k] / n for k in fr) if nr else None
            w = np.array([model[c]["w_incl"] for c in cases]); ok = np.array([P[i] is not None for i in range(n)])
            hit = np.array([P[i] == md[i] for i in range(n)], dtype=float)
            tc["rater_model"][name] = {
                "top1": r(top1(ix)), "top1_ci95": [r(x) for x in boot_ci(top1, n, rng)],
                "top2": r(top2(ix)), "top2_ci95": [r(x) for x in boot_ci(top2, n, rng)],
                "kappa": r(kpm(ix)), "kappa_ci95": [r(x) for x in boot_ci(kpm, n, rng)],
                "chance_top1_rater_marginal": r(chance),
                "top1_weighted_by_inverse_inclusion": r((w[ok] * hit[ok]).sum() / w[ok].sum()) if ok.any() else None}
        
        groups = {t: [i for i in range(n) if md[i] == t] for t in TOPICS}
        big = [t for t in TOPICS if len(groups[t]) >= MIN_TOPIC_N]
        pooled = [i for t in TOPICS if t not in big for i in groups[t]]
        tl = {}
        for t, idxs in [(t, groups[t]) for t in big] + [("pooled_small_topics", pooled)]:
            tl[t] = {"n": len(idxs),
                     "rater_A_top1": r(np.mean([pa[i] == md[i] for i in idxs if pa[i]])) if idxs else None,
                     "rater_B_top1": r(np.mean([pb[i] == md[i] for i in idxs if pb[i]])) if idxs else None,
                     "inter_rater_raw": r(np.mean([pa[i] == pb[i] for i in idxs if pa[i] and pb[i]])) if idxs else None}
        tc["topic_level"] = tl
        tc["topic_level_rule"] = f"model-dominant topics with >= {MIN_TOPIC_N} sampled articles; others pooled"
        
        by_conf = {}
        for name, P, R in (("A", pa, RA[2]), ("B", pb, RB[2])):
            d = defaultdict(list)
            for i, c in enumerate(cases):
                cf = R.get(c, {}).get("conf")
                if cf and P[i]: d[cf].append(P[i] == md[i])
            by_conf[name] = {int(k): {"n": len(v), "top1": r(np.mean(v))} for k, v in sorted(d.items())}
        tc["top1_by_confidence"] = by_conf
        wts = np.array([model[c]["weight"] for c in cases]); cut = np.percentile(wts, [100 / 3, 200 / 3])
        terc = np.digitize(wts, cut)
        tc["agreement_by_model_weight_tertile"] = {
            int(k): {"n": int((terc == k).sum()), "weight_range": [r(wts[terc == k].min()), r(wts[terc == k].max())],
                     "rater_A_top1": r(np.mean([pa[i] == md[i] for i in range(n) if terc[i] == k and pa[i]])),
                     "rater_B_top1": r(np.mean([pb[i] == md[i] for i in range(n) if terc[i] == k and pb[i]])),
                     "inter_rater_raw": r(np.mean([pa[i] == pb[i] for i in range(n) if terc[i] == k and pa[i] and pb[i]]))}
            for k in range(3)}
        report["task_C"] = tc

        
        json.dump(report, open(f"{g.out}/expert_eval_summary.json", "w"), indent=2, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
        with open(f"{g.out}/deidentified_ratings_taskC.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["review_case_id", "rater_A_primary", "rater_A_secondary", "rater_A_confidence",
                                           "rater_B_primary", "rater_B_secondary", "rater_B_confidence", "model_dominant"])
            for i, c in enumerate(cases):
                w.writerow([c, pa[i], sa[i], RA[2].get(c, {}).get("conf"), pb[i], sb[i], RB[2].get(c, {}).get("conf"), md[i]])
        with open(f"{g.out}/deidentified_ratings_taskAB.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["task", "id", "rater_A", "rater_B", "reference"])
            for j, i in enumerate(items): w.writerow(["B", i, RA[0].get(i, {}).get("answer"), RB[0].get(i, {}).get("answer"), key[i]["intruder"]])
            for t, a, b in zip(TOPICS, xa, xb): w.writerow(["A", t, a, b, ""])
        md_lines = ["# Expert evaluation: pre-specified results", "",
                    f"Task B pooled intrusion accuracy: {tb['pooled']['accuracy']} {tb['pooled']['ci95']} (chance {tb['chance']}).",
                    f"Task A overall mean rating: {ta['overall_mean']}; share 4-5: {ta['share_4_or_5']}; weighted kappa: {ta['quadratic_weighted_kappa']}.",
                    f"Task C inter-rater kappa: {tc['inter_rater']['kappa']} {tc['inter_rater']['kappa_ci95']}; raw agreement: {tc['inter_rater']['raw_agreement']}.",
                    *[f"Task C rater {k}-model top-1: {v['top1']} {v['top1_ci95']}; top-2: {v['top2']}; kappa: {v['kappa']}; chance top-1: {v['chance_top1_rater_marginal']}."
                      for k, v in tc["rater_model"].items()]]
        open(f"{g.out}/expert_eval_report.md", "w").write("\n".join(md_lines) + "\n")
        print("\n".join(md_lines))

    if True:
        main()

def _fig_workflow():
    import sys
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    OUT = sys.argv[1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2})
    stages = [
        ("1  Sources", "ToTA XML (289)\nWTO RTA-IS files (76)\naudited case PDFs (5)", "3.1"),
        ("2  Text recovery", "PDF text layer, geometry,\nOCR for 4 scanned texts;\nheading audits", "3.1"),
        ("3  Segmentation", "34,520 articles;\nscope and document-\ntype flags", "3.2"),
        ("4  Representation", "normalization, phrases,\n5000-term vocabulary;\nfamily split 60:20:20", "3.3"),
        ("5  DETM fit", "NMF initialization;\nK = 16, six periods;\nθ prevalence, β words", "3.4"),
        ("6  Interpretation", "source-linked labels;\ninstrument-equal\nprevalence; adjustment", "3.5"),
        ("7  Validation", "LDA, ETM, ablation;\nseeds and refits; DESTA;\nexpert evaluation", "3.6–3.7"),
    ]
    fig, ax = plt.subplots(figsize=(6.9, 3.6)); ax.set_xlim(0, 4.0); ax.set_ylim(0, 2.05); ax.axis("off")
    W, H = 0.93, 0.82
    pos = [(0.02, 1.15), (1.03, 1.15), (2.04, 1.15), (3.05, 1.15), (3.05, 0.1), (2.04, 0.1), (1.03, 0.1)]
    for i, ((title, body, sec), (x, y)) in enumerate(zip(stages, pos)):
        core = i == 4
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.012,rounding_size=0.04",
                                    fc="#DCEAF5" if core else "#F4F6F8", ec="#0072B2" if core else "#8A99A6", lw=1.1))
        ax.text(x + 0.05, y + H - 0.06, title, ha="left", va="top", fontsize=7.9, fontweight="bold", color="#1F2D3A")
        ax.text(x + 0.05, y + H - 0.24, body, ha="left", va="top", fontsize=6.4, color="#2F3E4C",
                linespacing=1.3)
        ax.text(x + W - 0.04, y + 0.04, "Sect. " + sec, ha="right", va="bottom", fontsize=6.8, color="#5A6B78", style="italic")
    arrow = dict(arrowstyle="-|>", color="#5A6B78", lw=1.0, mutation_scale=9)
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        ax.annotate("", xy=(pos[b][0], pos[b][1] + H / 2), xytext=(pos[a][0] + W, pos[a][1] + H / 2), arrowprops=arrow)
    ax.annotate("", xy=(pos[4][0] + W / 2, pos[4][1] + H), xytext=(pos[3][0] + W / 2, pos[3][1]), arrowprops=arrow)
    for a, b in [(4, 5), (5, 6)]:
        ax.annotate("", xy=(pos[b][0] + W, pos[b][1] + H / 2), xytext=(pos[a][0], pos[a][1] + H / 2), arrowprops=arrow)
    ax.text(0.47, 0.51, "Outputs\nthematic map\ntemporal shifts\nvocabulary change\ncase profiles",
            ha="center", va="center", fontsize=6.4, color="#2F3E4C", linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#B8C3CC", lw=0.8, ls="--"))
    ax.annotate("", xy=(0.47 + 0.33, 0.51), xytext=(pos[6][0], pos[6][1] + H / 2), arrowprops=arrow)
    fig.savefig(OUT, dpi=320, bbox_inches="tight"); print("saved", OUT)

def _fig_map():
    import sys, re, textwrap
    from pathlib import Path
    import pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    def load_labels(p):
        import json as _j, re as _r
        from pathlib import Path as _P
        p = _P(p)
        if p.suffix == ".json":
            return _j.loads(p.read_text(encoding="utf-8"))
        return dict(_r.findall(r"^\| (T\d\d) \| ([^|]+?) \|", p.read_text(encoding="utf-8"), flags=_r.M))
    R = Path(sys.argv[1]) / "results"; label = load_labels(sys.argv[2])
    PERIOD = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    CORE, WEAK = {"T03", "T08", "T06", "T12"}, {"T15"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
    d = pd.read_csv(R / "joint_prevalence.csv"); m = d.pivot(index="topic", columns="period", values="mean") * 100
    fig, ax = plt.subplots(figsize=(6.8, 7.0)); fig.subplots_adjust(left=.39, right=.94, bottom=.12, top=.99)
    im = ax.imshow(m, aspect="auto", cmap="Blues", vmin=0, vmax=max(15, m.to_numpy().max()))
    ax.set_yticks(range(len(m)), [t + "  " + textwrap.fill(label[t], 29) for t in m.index], fontsize=8.5)
    for t, tl in zip(m.index, ax.get_yticklabels()):
        if t in CORE: tl.set_fontweight("bold")
        if t in WEAK: tl.set_fontstyle("italic")
    ax.set_xticks(range(6), PERIOD, rotation=30, ha="right", fontsize=8.5); ax.set_xlabel("Signature period")
    for i in range(len(m)):
        for j in range(6):
            v = m.iloc[i, j]; ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="white" if v > m.to_numpy().max() * .57 else "#263B4B")
    fig.colorbar(im, ax=ax, pad=.025, shrink=.78, label="Treaty-equal mean topic share (%)")
    fig.savefig(sys.argv[3], bbox_inches="tight"); print("ok")

def _fig_trajectories():
    import sys, json, textwrap
    import numpy as np, pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ROOT, OUT = sys.argv[1], sys.argv[2]
    V = str(ROOT)
    PERIOD = ["1995–99", "2000–04", "2005–09", "2010–14", "2015–19", "2020–25"]
    COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 320, "axes.titleweight": "semibold"})
    LABEL = {"T03": "Tariff disciplines and safeguards", "T08": "WTO rights, exceptions, and emergency measures",
             "T06": "Product definitions and sectoral regulation", "T12": "Panels and arbitration proceedings",
             "T15": "Joint institutions and implementation", "T11": "Entry into force and final clauses"}
    d = pd.read_csv(f"{V}/results/joint_prevalence.csv")
    s = pd.read_csv(f"{V}/results/aggregation_sensitivity.csv")
    s = s[(s.weighting == "treaty_equal") & (s.scope == "exclude_continuity_and_accessions")]

    fig, axs = plt.subplots(2, 3, figsize=(6.8, 6.2), sharex=True)
    for ax, t, c in zip(axs.flat, ["T03", "T08", "T06", "T12", "T15", "T11"], COLORS):
        g = d[d.topic.eq(t)].sort_values("period")
        ax.plot(range(6), g["mean"] * 100, "o-", color=c, linewidth=1.8, markersize=4, label="All instruments")
        ax.fill_between(range(6), g.lo * 100, g.hi * 100, color=c, alpha=.16)
        if t == "T11":
            e = s[s.topic.eq(t)].sort_values("period")
            ax.plot(range(6), e["mean"] * 100, "s--", color="#4D4D4D", linewidth=1.3, markersize=3.5,
                    label="Excl. continuity and\naccession instruments")
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        ax.set_title(t + "  " + textwrap.fill(LABEL[t], 23), fontsize=9)
        ax.set_xticks(range(6), PERIOD, rotation=35, ha="right", fontsize=8.5)
        ax.set_ylabel("Mean topic share (%)", fontsize=8.5)
        ax.grid(axis="y", alpha=.15)
    fig.tight_layout(h_pad=1.6, w_pad=1.0)
    fig.savefig(OUT, bbox_inches="tight")
    print("saved", OUT)

def _fig_composition():
    import sys, re, textwrap
    from pathlib import Path
    import numpy as np, pandas as pd
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    def load_labels(p):
        import json as _j, re as _r
        from pathlib import Path as _P
        p = _P(p)
        if p.suffix == ".json":
            return _j.loads(p.read_text(encoding="utf-8"))
        return dict(_r.findall(r"^\| (T\d\d) \| ([^|]+?) \|", p.read_text(encoding="utf-8"), flags=_r.M))
    R = Path(sys.argv[1]) / "results"; label = load_labels(sys.argv[2])
    HL = ["T11", "T15"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
    c = pd.read_csv(R / "temporal_contrasts.csv"); c = c[c.contrast.eq("pre2015_to_last")].sort_values("topic")
    s = pd.read_csv(R / "aggregation_sensitivity.csv"); s = s[s.weighting.eq("treaty_equal")]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 7.6), sharey=True)
    y = np.arange(len(c))
    for ax in axs:
        for t in HL:
            i = list(c.topic).index(t); ax.axhspan(i - .45, i + .45, color="#FFF1CC", zorder=0)
    for off, pre, col, lbl in [(-.12, "", "#0072B2", "Unadjusted"), (.12, "adjusted_", "#D55E00", "Composition adjusted")]:
        point = c["change_pp" if pre == "" else "adjusted_pp"].to_numpy(); lo = c["lo_pp" if pre == "" else "adjusted_lo_pp"].to_numpy(); hi = c["hi_pp" if pre == "" else "adjusted_hi_pp"].to_numpy()
        axs[0].errorbar(point, y + off, xerr=np.maximum(np.vstack([point - lo, hi - point]), 0), fmt="o", markersize=3.4, capsize=2, color=col, label=lbl, elinewidth=.9)
    for off, scope, col, lbl in [(-.18, "all", "#0072B2", "All"), (0, "exclude_continuity", "#E69F00", "Excl. continuity"), (.18, "exclude_continuity_and_accessions", "#009E73", "Excl. both types")]:
        z = s[s.scope.eq(scope)].pivot(index="topic", columns="period", values="mean").reindex(c.topic)
        axs[1].plot(100 * (z[5] - z[3]), y + off, "o", markersize=3.5, color=col, label=lbl)
    axs[0].set_yticks(y, [t + "  " + textwrap.fill(label[t], 28) for t in c.topic], fontsize=8.5)
    for t, tl in zip(c.topic, axs[0].get_yticklabels()):
        if t in HL: tl.set_fontweight("bold")
    axs[0].invert_yaxis()
    for ax in axs:
        ax.axvline(0, color="#7C8E99", linewidth=.8); ax.grid(axis="x", alpha=.13)
        ax.set_xlabel("2020–25 minus 2010–14\n(percentage points)", fontsize=8.5)
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.11))
    axs[0].set_title("Conditional 95% family-\nbootstrap intervals", fontsize=8.5)
    axs[1].set_title("Fixed-representation\ndocument-scope sensitivity", fontsize=8.5)
    fig.tight_layout(w_pad=1.4); fig.savefig(sys.argv[3], bbox_inches="tight"); print("ok")

def _figures_v3():
    from pathlib import Path
    import json, textwrap
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    P=ROOT;R=P/'results';F=Path(OUT_DIR);F.mkdir(parents=True,exist_ok=True)
    PERIOD=['1995–99','2000–04','2005–09','2010–14','2015–19','2020–25']
    COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':320,'pdf.fonttype':42,'axes.titleweight':'semibold'})

    def save(fig,name):
        fig.savefig(F/f'{name}.png',bbox_inches='tight')
        fig.savefig(F/f'{name}.pdf',bbox_inches='tight')
        plt.close(fig)

    def labels():
        return {x['topic']:x['en'] for x in json.loads((P/'editorial/topic_labels.json').read_text())['topics']}

    def corpus():
        d=pd.read_csv(R/'joint_treaty_topics.csv').fillna('')
        cont=d.is_continuity.astype(str).str.lower().isin(['true','1','1.0'])
        acc=d.is_accession.astype(str).str.lower().isin(['true','1','1.0'])
        kind=np.where(cont,'Continuity',np.where(acc,'Accession','Other instruments'))
        g=pd.crosstab(d.period,kind).reindex(range(6),fill_value=0)
        fig,axs=plt.subplots(1,2,figsize=(6.8,3.7),gridspec_kw={'width_ratios':[1.35,1]})
        base=np.zeros(6)
        for name,c in [('Other instruments','#0072B2'),('Continuity','#E69F00'),('Accession','#CC79A7')]:
            v=g[name].to_numpy() if name in g else np.zeros(6)
            axs[0].bar(range(6),v,bottom=base,color=c,label=name,width=.68);base+=v
        for i,n in enumerate(base):axs[0].text(i,n+1,str(int(n)),ha='center',fontsize=8.5)
        axs[0].set_xticks(range(6),PERIOD,rotation=30,ha='right',fontsize=8.5)
        axs[0].set(ylabel='Analyzable treaty instruments',xlabel='Signature period',ylim=(0,base.max()*1.20))
        fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=8.5,loc='upper center',bbox_to_anchor=(.53,1.04),ncol=3)
        a=d.groupby('period').articles.sum().reindex(range(6))
        axs[1].bar(range(6),a,color='#568B9B',width=.68)
        for i,n in enumerate(a):axs[1].text(i,n+a.max()*.02,f'{n:,}',ha='center',fontsize=8.5)
        axs[1].set_xticks(range(6),PERIOD,rotation=30,ha='right',fontsize=8.5)
        axs[1].set(ylabel='Eligible main-text articles',xlabel='Signature period',ylim=(0,a.max()*1.18))
        for ax in axs:ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.set_axisbelow(True);ax.grid(axis='y',alpha=.13)
        fig.tight_layout(w_pad=2);save(fig,'Figure2_corpus_composition')

    def cases(label):
        d=pd.read_csv(R/'case_profiles.csv');d=d[d.weighting.eq('article')]
        m=d.pivot(index='topic',columns='treaty',values='mean').sort_index()*100
        order=[n for key in ['RCEP','USMCA','EPA','CPTPP','AfCFTA'] for n in m.columns if key.lower() in n.lower()]
        m=m.loc[:,list(dict.fromkeys(order)) or list(m.columns)]
        fig,ax=plt.subplots(figsize=(6.8,6.4));fig.subplots_adjust(left=.40,right=.94,bottom=.13,top=.98)
        im=ax.imshow(m,aspect='auto',cmap='Blues',vmin=0,vmax=max(15,m.to_numpy().max()))
        ax.set_yticks(range(len(m)),[t+'  '+textwrap.fill(label[t],29) for t in m.index],fontsize=8.5)
        ax.set_xticks(range(len(m.columns)),[t.replace(' ', '\n') for t in m.columns],fontsize=8.5)
        for i in range(len(m)):
            for j in range(len(m.columns)):
                v=m.iloc[i,j];ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=8.5,color='white' if v>m.to_numpy().max()*.58 else '#263B4B')
        fig.colorbar(im,ax=ax,pad=.025,shrink=.8,label='Article-mean topic share (%)')
        save(fig,'Figure7_major_agreement_profiles')

    def lexical(label,selection):
        tag=json.loads((R/'substantive_analysis_summary.json').read_text())['tag']
        b=np.load(P/'model/runs'/f'{tag}_outputs.npz')['beta'];v=json.loads((P/'data/vocabulary_joint_full.json').read_text());look={w:i for i,w in enumerate(v)}
        fig,axs=plt.subplots(2,2,figsize=(6.8,7.9))
        for ax,item in zip(axs.flat,selection['lexical']):
            t=item['topic'];k=int(t[1:])-1
            for w,col in zip(item['words'],COLORS):
                ax.plot(range(6),b[:,k,look[w]]*100,'o-',label=w.replace('_',' '),color=col,linewidth=1.5,markersize=3)
            ax.set_title(t+'  '+textwrap.fill(label[t],27),fontsize=9)
            ax.set_xticks(range(6),PERIOD,rotation=30,ha='right',fontsize=8.5)
            ax.set_ylabel('Within-topic word probability (%)',fontsize=8.5);ax.legend(frameon=False,fontsize=8.5,loc='upper center',bbox_to_anchor=(.5,-.32),ncol=2,columnspacing=1.1,handlelength=1.5);ax.grid(axis='y',alpha=.13)
        fig.tight_layout(h_pad=3.0,w_pad=1.5);save(fig,'Figure6_within_topic_vocabulary')
    return dict(corpus=corpus, lexical=lexical, cases=cases, P=P)

def _labels():
    lab = json.loads(Path(LABELS).read_text(encoding='utf-8'))
    assert len(lab) == 16, 'topic_labels.json must hold 16 labels'
    return lab

def figures(out=None):
    global OUT_DIR
    out = Path(out or WORK/'figures'); out.mkdir(parents=True, exist_ok=True)
    _with_argv('fig1', _fig_workflow, [out/'Figure1_workflow.png'])
    OUT_DIR = out
    fv = _figures_v3()
    fv['corpus']()
    _with_argv('fig3', _fig_map, [ROOT, LABELS, out/'Figure3_prevalence_map.png'])
    _with_argv('fig4', _fig_trajectories, [ROOT, out/'Figure4_topic_trajectories.png'])
    _with_argv('fig5', _fig_composition, [ROOT, LABELS, out/'Figure5_composition_and_scope.png'])
    selection = json.loads((ROOT/'editorial/figure_selection.json').read_text())
    label = _labels()
    fv['lexical'](label, selection)
    fv['cases'](label)
    print(sorted(p.name for p in out.glob('Figure*.png')))

def eval_analyze(extra):
    if extra:
        return _with_argv('eval-analyze', _eval_analyze, extra)
    r, e = WORK/'returned', WORK/'eval'
    return _with_argv('eval-analyze', _eval_analyze, [
        '--a1', r/'Rater_A_Part1_TaskB_completed.xlsx', '--a2', r/'Rater_A_Part2_TasksA_C_completed.xlsx',
        '--b1', r/'Rater_B_Part1_TaskB_completed.xlsx', '--b2', r/'Rater_B_Part2_TasksA_C_completed.xlsx',
        '--key', e/'AUTHORS_ONLY_answer_key.xlsx', '--model', e/'separate_model_reference_key.csv',
        '--out', WORK/'results_expert_eval'])

def _cmds(extra):
    W = WORK
    return {
        'analyze':         lambda: _with_argv('analyze', _analyze, extra),
        'phase1':          lambda: _with_argv('phase1', _phase1, [ROOT, W/'results_phase1']),
        'term-allocation': lambda: _with_argv('term-allocation', _term_allocation, [ROOT, W/'results_phase1']),
        'k-robustness':    lambda: _with_argv('k-robustness', _k_robustness, [ROOT, W/'k_robustness.csv']),
        'phase2':          lambda: _with_argv('phase2', _phase2, [ROOT, W/'results_phase2']),
        'eval-analyze':    lambda: eval_analyze(extra),
        'phase3':          lambda: _with_argv('phase3', _phase3, [ROOT, W, W/'results_phase3']),
        'phase4':          lambda: _with_argv('phase4', _phase4, [ROOT, W, W/'results_phase4']),
        'phase5':          lambda: _with_argv('phase5', _phase5, [ROOT, W, W/'results_phase5']),
        'phase6':          lambda: _with_argv('phase6', _phase6, [ROOT, W, W/'results_phase6']),
        'phase7':          lambda: _with_argv('phase7', _phase7, [ROOT, W/'results_phase7']),
        'table4':          lambda: _with_argv('table4', _table4, [ROOT, W, LABELS]),
        'figures':         lambda: figures(_opt(extra, '--out')),
        'baselines':       lambda: _with_argv('baselines', _baselines, extra),
        'eval-materials':  lambda: _with_argv('eval-materials', _eval_materials, [ROOT, W/'eval']),
    }

ALL = ['analyze', 'phase1', 'term-allocation', 'k-robustness', 'phase2', 'eval-analyze',
       'phase3', 'phase4', 'phase5', 'phase6', 'phase7', 'table4', 'figures']

def _opt(extra, name):
    return extra[extra.index(name)+1] if name in extra else None

def main(argv=None):
    global ROOT, WORK, LABELS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=str(ROOT))
    p.add_argument('--work', default=str(WORK))
    p.add_argument('--labels', default=str(LABELS))
    p.add_argument('command', choices=ALL+['baselines', 'eval-materials', 'all'])
    p.add_argument('args', nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    ROOT, WORK, LABELS = Path(a.root).resolve(), Path(a.work).resolve(), Path(a.labels).resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    cmds = _cmds(a.args)
    for name in (ALL if a.command == 'all' else [a.command]):
        print(f'== {name}', flush=True)
        if a.command == 'all' and name == 'analyze':
            _with_argv('analyze', _analyze, [])
        else:
            cmds[name]()

if __name__ == '__main__':
    main()
