"""Recompute the paper's numerical tables from saved cost/gain arrays.

This entry point needs NumPy only. It never writes figures or manuscript files,
and does not claim to rerun trained mechanisms without their checkpoints.
"""
from __future__ import annotations
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
MAIN=['constant_original','dictatorial','percentile_interpolated','pp_pgm_no_phantoms','prnn']
LEARNING=['moulinnet','regretnet_nm','best_fixed_ranks','fitted_constant','dictatorial','pp_pgm_no_phantoms','prnn']
PHANTOM=['pp_pgm_no_phantoms','pp_pgm_learned_phantoms','prnn']
CONTEXT=['no_phantom','quantile_m4','corner_m4','neural_finetuned_m4','context_constant']
UNIFORM=['no_phantom','old_frozen_replay','symmetric','role_diagonal','role_horizontal','validation_selected']
METRICS=['social_cost','mean_cost','mean_gain','mean_profile_max_gain','max_detected_gain']

def read_json(p):return json.loads(Path(p).read_text())
def write_json(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def close(actual,expected,label,rtol=2e-5,atol=2e-7):
 if not math.isclose(float(actual),float(expected),rel_tol=rtol,abs_tol=atol):raise ValueError(f'{label}: {actual} != {expected}')
def finite_nonnegative(a,label):
 if not np.all(np.isfinite(a)) or np.min(a)<-1e-7:raise ValueError(label+' contains invalid costs/gains')
def expected_cases():
 for K in [1,2,3]:
  for n in [5,8,10,15]:
   for seed in range(3):
    for m in MAIN:yield 'main',2,n,K,seed,m
 for K in [2,3]:
  for seed in range(3):
   for m in LEARNING:yield 'learning',1,5,K,seed,m
 for seed in range(3):
  for m in PHANTOM:yield 'phantom',2,10,2,seed,m
 for d,n,K in [(2,50,5),(3,100,10)]:
  for m in MAIN:yield 'scale',d,n,K,0,m

def load_main(root):
 records=[];shared={}
 for suite,d,n,K,seed,method in expected_cases():
  folder=root/suite/f'd{d}_n{n}_k{K}'/f'seed{seed}'/'evaluation'
  j=read_json(folder/f'{method}.json')
  with np.load(folder/f'{method}.npz',allow_pickle=False) as z:c,g,agents=z['costs'],z['gains'],z['agent_indices']
  assert (j['method'],j['data']['d'],j['data']['n'],j['data']['K'],j['data']['seed'])==(method,d,n,K,seed)
  assert c.shape==(300,n) and g.shape==(128,min(n,20))
  assert agents.tolist()==j['requested_evaluation']['agents']
  finite_nonnegative(c,str(folder));finite_nonnegative(g,str(folder))
  p=j['requested_evaluation'];b={k:p[k] for k in ['profiles','agents','steps','lr','restarts','random_candidates','seed']}
  identity=(suite,d,n,K,seed)
  if identity in shared:assert shared[identity]==(b,j['data'])
  shared[identity]=(b,j['data'])
  assert p['profiles']==128 and p['steps']==50 and p['lr']==.05 and p['restarts']==4 and p['random_candidates']==32
  sc=c.sum(1)
  metrics={'social_cost':float(sc.mean()),'mean_cost':float(c.mean()),'social_cost_profile_sd':float(sc.std(ddof=1)),
           'mean_gain':float(g.mean()),'mean_profile_max_gain':float(g.max(1).mean()),'max_detected_gain':float(g.max()),'p99_detected_gain':float(np.quantile(g,.99))}
  for k,v in metrics.items():close(v,j['summary'][k],str(folder)+' '+k)
  records.append({'suite':suite,'d':d,'n':n,'K':K,'seed':seed,'method':method,**metrics})
 return records

def load_uniform(root):
 result=[]
 for seed in range(3):
  folder=root/'uniform_initialization'/f'seed{seed}'
  base=np.load(folder/'no_phantom_evaluation.npz',allow_pickle=False)['costs']
  for method in UNIFORM:
   j=read_json(folder/f'{method}_evaluation.json')
   with np.load(folder/f'{method}_evaluation.npz',allow_pickle=False) as z:
    costs=z['costs'];delta=z['paired_difference']
   assert costs.shape==(300,);finite_nonnegative(costs,str(folder))
   assert np.allclose(delta,costs-base,rtol=2e-5,atol=2e-7)
   metrics={'social_cost':float(costs.mean()),'profile_sd':float(costs.std(ddof=1)),
            'paired_difference_vs_no_phantom':float(delta.mean()),'improvement_pct_vs_no_phantom':float(100*(base.mean()-costs.mean())/base.mean())}
   for k,v in metrics.items():close(v,j[k],str(folder)+' '+method+' '+k,atol=3e-5)
   result.append({'seed':seed,'method':method,**metrics})
 return result

def load_context(root):
 rows=[]
 for scenario in ['stable_context','latent_translation']:
  for seed in range(3):
   folder=root/'context_confirmation'/scenario/f'seed{seed}'
   with np.load(folder/'no_phantom.npz',allow_pickle=False) as z:base=z['social_cost'];positions=z['positions'];context=z['public_context']
   for method in CONTEXT:
    j=read_json(folder/f'{method}.json')
    with np.load(folder/f'{method}.npz',allow_pickle=False) as z:
     x,y,c,g,sc=z['positions'],z['facilities'],z['individual_costs'],z['gains'],z['social_cost']
     assert np.array_equal(positions,x) and np.array_equal(context,z['public_context'])
     assert c.shape==(1000,10) and g.shape==(128,10)
     geometric=np.linalg.norm(x[:,:,None,:]-y[:,None,:,:],axis=-1).min(-1)
     assert np.allclose(geometric,c,rtol=2e-5,atol=2e-7)
     assert np.allclose(c.sum(1),sc,rtol=2e-5,atol=2e-7)
     assert np.allclose(sc-base,z['paired_delta_vs_no_phantom'],rtol=2e-5,atol=2e-7)
    finite_nonnegative(c,str(folder));finite_nonnegative(g,str(folder))
    metrics={'social_cost':float(sc.mean()),'mean_cost':float(c.mean()),'social_cost_profile_sd':float(sc.std(ddof=1)),
             'mean_gain':float(g.mean()),'mean_profile_max_gain':float(g.max(1).mean()),'max_detected_gain':float(g.max()),
             'paired_delta_vs_no_phantom':float((sc-base).mean()),'improvement_pct_vs_no_phantom':float(100*(base.mean()-sc.mean())/base.mean())}
    for k,v in metrics.items():close(v,j[k],scenario+' '+method+' '+k,atol=3e-5)
    rows.append({'scenario':scenario,'seed':seed,'method':method,**metrics})
 return rows

def load_audits(root):
 rows=[]
 for seed in range(3):
  p=root/'regret_audit/d2_n10_k2'/f'seed{seed}';j=read_json(p/'audit.json')
  with np.load(p/'gains.npz',allow_pickle=False) as z:
   weak,strong=z['weak'],z['strong'];assert weak.shape==strong.shape==(128,10)
   assert np.all(strong>=weak-1e-8)
  metrics={'weak_mean_gain':float(weak.mean()),'strong_mean_gain':float(strong.mean()),
           'weak_mean_profile_max':float(weak.max(1).mean()),'strong_mean_profile_max':float(strong.max(1).mean())}
  for k,v in metrics.items():close(v,j[k],str(p)+' '+k)
  rows.append({'seed':seed,**metrics})
 return rows

def aggregate(rows,keys,metrics):
 groups=defaultdict(list)
 for row in rows:groups[tuple(row[k] for k in keys)].append(row)
 result=[]
 for key,rs in groups.items():
  row=dict(zip(keys,key));row['n_seeds']=len(rs)
  for metric in metrics:
   values=np.asarray([r[metric] for r in rs],dtype=float)
   row[metric]=float(values.mean());row[metric+'_seed_sd']=float(values.std(ddof=1)) if len(values)>1 else None
  result.append(row)
 return result

def write_csv(path,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def training_rows(root):
 rows=[]
 groups=[('main_grid',list((root/'main').glob('*/seed*/training_config.json'))),
         ('one_dimensional',list((root/'learning').glob('*/seed*/prnn_training/training_config.json'))),
         ('scale_2d',[root/'scale/d2_n50_k5/seed0/training_config.json']),
         ('scale_3d',[root/'scale/d3_n100_k10/seed0/training_config.json'])]
 for label,paths in groups:
  cfgs=[read_json(p)['config'] for p in paths];assert cfgs,label
  row={'experiment':label,'replications':len(cfgs),'train_profiles':2000,'validation_profiles':256,'test_profiles':300,
       'checked_agents_n_to_m':'; '.join(f'{n}:{m}' for n,m in sorted({(x['n'],x['inc_agent_sample']) for x in cfgs}))}
  for key in ['steps','batch_size','lr_mech','adv_lr','d_model','n_heads','n_enc_layers','n_dec_layers','dropout','out_tau','weight_decay','adv_steps','adv_samples','ent_coef','baseline_momentum','reward_temp','use_soft_hinge','hinge_beta','lambda0','mu','lambda_update_every','lambda_cap']:
   values={json.dumps(c[key],sort_keys=True) for c in cfgs};assert len(values)==1,(label,key);row[key]=cfgs[0][key]
  row['incentive_aggregation']=cfgs[0]['agg_cfg']['agg'];rows.append(row)
 return rows

def build_tables(root):
 main=load_main(root);uniform=load_uniform(root);context=load_context(root);audits=load_audits(root)
 grouped=aggregate(main,['suite','d','n','K','method'],METRICS)
 tables={1:[x for x in grouped if x['suite']=='main'],3:[x for x in grouped if x['suite']=='phantom'],6:[x for x in grouped if x['suite']=='learning'],12:[x for x in grouped if x['suite']=='scale']}
 ranks=[]
 for K in [1,2,3]:
  for n in [5,8,10,15]:
   rs=[x for x in tables[1] if x['K']==K and x['n']==n];vals={x['method']:x['social_cost'] for x in rs};best=min(vals.values())
   ranks.append({'d':2,'n':n,'K':K,'lowest_mean_methods':'; '.join(m for m in MAIN if abs(vals[m]-best)<=1e-10),'lowest_mean_social_cost':best,
                 'prnn_reduction_vs_pp_pgm_percent':100*(vals['pp_pgm_no_phantoms']-vals['prnn'])/vals['pp_pgm_no_phantoms']})
 tables[2]=ranks
 tables[4]=[x for x in aggregate(uniform,['method'],['social_cost','improvement_pct_vs_no_phantom']) if x['method']!='validation_selected']
 tables[5]=aggregate(context,['scenario','method'],METRICS+['improvement_pct_vs_no_phantom'])
 tables[7]=training_rows(root)
 for K in [1,2,3]:tables[7+K]=[x for x in tables[1] if x['K']==K]
 tables[11]=audits
 return tables,{'main':main,'uniform':uniform,'context':context,'audits':audits}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,default=ROOT/'results/reference');p.add_argument('--output',type=Path,default=ROOT/'results/tables');args=p.parse_args()
 tables,rows=build_tables(args.reference);args.output.mkdir(parents=True,exist_ok=True)
 names={1:'main_benchmark',2:'cost_rankings',3:'single_start_phantoms',4:'uniform_initialization',5:'context_anchors',6:'one_dimensional_learning',7:'training_configuration',8:'terminal_gains_k1',9:'terminal_gains_k2',10:'terminal_gains_k3',11:'search_strength',12:'large_scale'}
 for no,table in sorted(tables.items()):write_csv(args.output/f'table{no:02}_{names[no]}.csv',table)
 write_json(args.output/'per_seed_metrics.json',rows)
 report={'raw_array_checks_passed':True,'main_method_seed_results':len(rows['main']),'uniform_method_seed_results':len(rows['uniform']),'context_method_scenario_seed_results':len(rows['context']),'search_audit_seeds':len(rows['audits']),'table_csv_files':12,'retrained_models':False,'scope':'Numeric aggregation from saved arrays; context costs also recomputed geometrically. Checkpoints are not required for this operation.','standard_deviation':'Sample SD across training seeds; blank for one-seed scale results.'}
 write_json(args.output/'verification.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
